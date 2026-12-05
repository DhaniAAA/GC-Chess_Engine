#include "thread.hpp"
#include "search.hpp"
#include "movegen.hpp"
#include "eval.hpp"
#include "book.hpp"
#include "tablebase.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {

using GetLogProcInfoExFn = BOOL(WINAPI*)(LOGICAL_PROCESSOR_RELATIONSHIP, PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, PDWORD);
using SetThreadGroupAffFn = BOOL(WINAPI*)(HANDLE, CONST GROUP_AFFINITY*, PGROUP_AFFINITY);

// Collect per-logical-CPU group affinities ordered physical cores first (better cache/SIMD under SMT)
std::vector<GROUP_AFFINITY> collect_processor_affinities() {
    std::vector<GROUP_AFFINITY> primarySlots;
    std::vector<GROUP_AFFINITY> smtSlots;

    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    auto pGetInfoEx = k32 ? reinterpret_cast<GetLogProcInfoExFn>(
        reinterpret_cast<std::uintptr_t>(GetProcAddress(k32, "GetLogicalProcessorInformationEx"))) : nullptr;

    if (pGetInfoEx) {
        DWORD bufLen = 0;
        pGetInfoEx(RelationProcessorCore, nullptr, &bufLen);
        if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && bufLen > 0) {
            std::vector<BYTE> buf(bufLen);
            if (pGetInfoEx(RelationProcessorCore,
                           reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                           &bufLen)) {
                BYTE* ptr = buf.data();
                BYTE* end = buf.data() + bufLen;
                while (ptr < end) {
                    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(ptr);
                    if (info->Relationship == RelationProcessorCore) {
                        bool assignedPrimary = false;
                        for (WORD g = 0; g < info->Processor.GroupCount; ++g) {
                            const GROUP_AFFINITY& ga = info->Processor.GroupMask[g];
                            KAFFINITY mask = ga.Mask;
                            while (mask) {
                                KAFFINITY lowest = mask & (~mask + 1);
                                GROUP_AFFINITY single{};
                                single.Mask = lowest;
                                single.Group = ga.Group;
                                if (!assignedPrimary) {
                                    primarySlots.push_back(single);
                                    assignedPrimary = true;
                                } else {
                                    smtSlots.push_back(single);
                                }
                                mask ^= lowest;
                            }
                        }
                    }
                    ptr += info->Size;
                }
            }
        }
    }

    primarySlots.insert(primarySlots.end(), smtSlots.begin(), smtSlots.end());
    return primarySlots;
}

void bind_thread_to_group(int threadId) {
    if (threadId < 0) return;

    static const std::vector<GROUP_AFFINITY> slots = collect_processor_affinities();
    if (slots.empty()) return;

    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    auto pSetGroupAff = k32 ? reinterpret_cast<SetThreadGroupAffFn>(
        reinterpret_cast<std::uintptr_t>(GetProcAddress(k32, "SetThreadGroupAffinity"))) : nullptr;
    if (!pSetGroupAff) return;

    const GROUP_AFFINITY& target = slots[static_cast<size_t>(threadId) % slots.size()];
    pSetGroupAff(GetCurrentThread(), &target, nullptr);
}

} // namespace
#else
namespace {
inline void bind_thread_to_group(int) {}
} // namespace
#endif

ThreadPool Threads;

SearchThread::SearchThread(int id)
    : threadId(id), workerSearch(std::make_unique<Search>()) {
    workerSearch->set_thread_id(id);
    nativeThread = std::thread(&SearchThread::idle_loop, this);
}

SearchThread::~SearchThread() {
    exit = true;
    if (workerSearch) {
        workerSearch->stop();
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        searching = true;
        cv.notify_one();
    }
    if (nativeThread.joinable()) {
        nativeThread.join();
    }
}

void SearchThread::clear_history() {
    if (workerSearch) {
        workerSearch->clear_history();
    }
}

void SearchThread::start_searching(const Board& rootBoard, const SearchLimits& limits) {
    std::lock_guard<std::mutex> lock(mutex);
    threadBoard.copy_with_history(rootBoard, historyBuf, 512);
    threadLimits = limits;
    searching = true;
    cv.notify_one();
}

void SearchThread::stop() {
    if (workerSearch) {
        workerSearch->stop();
    }
}

void SearchThread::wait_for_search_finished() {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [this] { return !searching; });
}

void SearchThread::idle_loop() {
    bind_thread_to_group(threadId);
    while (!exit) {
        std::unique_lock<std::mutex> lock(mutex);
        searching = false;
        cv.notify_one();
        cv.wait(lock, [this] { return searching || exit; });
        if (exit) break;
        lock.unlock();

        workerSearch->start(threadBoard, threadLimits);
    }
}

ThreadPool::ThreadPool() : numThreads(1) {}

ThreadPool::~ThreadPool() {
    stop();
    wait_for_search_finished();
    helpers.clear();
}

void ThreadPool::set_thread_count(int count) {
    stop();
    wait_for_search_finished();
    helpers.clear();

    numThreads = std::clamp(count, 1, MAX_THREADS);
    for (int i = 1; i < numThreads; ++i) {
        helpers.push_back(std::make_unique<SearchThread>(i));
    }
}

void ThreadPool::start_thinking(Board& board, const SearchLimits& limits) {
    wait_for_search_finished();

    Board mainBoard;
    mainBoard.copy_with_history(board, mainHistoryBuf, 512);

    Searcher.set_thread_id(0);
    if (numThreads > 1) {
        bind_thread_to_group(0);
    }

    // Launch helper threads (if numThreads > 1)
    for (auto& helper : helpers) {
        helper->start_searching(board, limits);
    }

    // Run main search on thread 0
    Searcher.start(mainBoard, limits);

    // Stop helpers as soon as main thread completes
    for (auto& helper : helpers) {
        helper->stop();
    }
    wait_for_search_finished();
}

void ThreadPool::stop() {
    Searcher.stop();
    for (auto& helper : helpers) {
        helper->stop();
    }
}

void ThreadPool::on_ponderhit() {
    Searcher.on_ponderhit();
    for (auto& helper : helpers) {
        // Helpers continue searching with updated main thread time control
        (void)helper;
    }
}

void ThreadPool::wait_for_search_finished() {
    for (auto& helper : helpers) {
        helper->wait_for_search_finished();
    }
}

U64 ThreadPool::total_nodes() const {
    U64 total = Searcher.stats().nodes;
    for (const auto& helper : helpers) {
        total += helper->nodes();
    }
    return total;
}

U64 ThreadPool::total_tb_hits() const {
    U64 total = Searcher.stats().tbHits;
    for (const auto& helper : helpers) {
        total += helper->tb_hits();
    }
    return total;
}

int ThreadPool::max_sel_depth() const {
    int maxSD = Searcher.stats().selDepth;
    for (const auto& helper : helpers) {
        maxSD = std::max(maxSD, helper->sel_depth());
    }
    return maxSD;
}

Move ThreadPool::best_move() const {
    return Searcher.best_move();
}

Move ThreadPool::ponder_move() const {
    return Searcher.ponder_move();
}

int ThreadPool::best_score() const {
    return Searcher.best_score();
}

void ThreadPool::clear_all_history() {
    Searcher.clear_history();
    for (auto& helper : helpers) {
        helper->clear_history();
    }
}
