/**
 * @Description :
 * @Author    : chenht2022
 * @Date     : 2024-07-17 12:25:51
 * @Version   : 1.0.0
 * @LastEditors : chenht2022
 * @LastEditTime : 2024-10-09 11:08:10
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#include "task_queue.h"
#include "cpu_expert_opts.h"
#include "cpu_expert_profile.h"

#include <pthread.h>
#include <sched.h>

#include <chrono>
#include <iostream>
#include <thread>

TaskQueue::TaskQueue() : done(false), pending(0) {
  if (kt_cpu_expert_opt_enabled("queue")) {
    node_pool = std::make_unique<Node[]>(kNodePoolSize);
    free_nodes.reserve(kNodePoolSize);
    for (size_t i = 0; i < kNodePoolSize; ++i) {
      node_pool[i].pooled = true;
      free_nodes.push_back(&node_pool[i]);
    }
  }
  Node* dummy = acquire_node();
  head.store(dummy, std::memory_order_relaxed);
  tail.store(dummy, std::memory_order_relaxed);
  workerThread = std::thread(&TaskQueue::worker, this);
}

TaskQueue::~TaskQueue() {
  {
    std::lock_guard<std::mutex> lock(mtx);
    done.store(true, std::memory_order_release);
  }
  cv.notify_all();
  if (workerThread.joinable()) workerThread.join();

  Node* node = head.load(std::memory_order_relaxed);
  while (node) {
    Node* next = node->next.load(std::memory_order_relaxed);
    if (!node->pooled) delete node;
    node = next;
  }
}

void TaskQueue::enqueue(std::function<void()> task) {
  Node* node = acquire_node();
  node->task = std::move(task);
  push_node(node);
}

void TaskQueue::enqueue_raw(void (*task)(void*), void* context) {
  Node* node = acquire_node();
  node->raw_task = task;
  node->raw_context = context;
  push_node(node);
}

TaskQueue::Node* TaskQueue::acquire_node() {
  std::lock_guard<std::mutex> lock(node_pool_mtx);
  if (!node_pool) return new Node();
  if (free_nodes.empty()) return new Node();
  Node* node = free_nodes.back();
  free_nodes.pop_back();
  node->task = nullptr;
  node->raw_task = nullptr;
  node->raw_context = nullptr;
  node->next.store(nullptr, std::memory_order_relaxed);
  return node;
}

void TaskQueue::release_node(Node* node) {
  node->task = nullptr;
  node->raw_task = nullptr;
  node->raw_context = nullptr;
  node->next.store(nullptr, std::memory_order_relaxed);
  if (!node->pooled) {
    delete node;
    return;
  }
  std::lock_guard<std::mutex> lock(node_pool_mtx);
  free_nodes.push_back(node);
}

void TaskQueue::push_node(Node* node) {
  node->enqueue_ns = KTCpuExpertProfile::enabled() ? KTCpuExpertProfile::now_ns() : 0;
  pending.fetch_add(1, std::memory_order_acq_rel);
  Node* prev = tail.exchange(node, std::memory_order_acq_rel);
  prev->next.store(node, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(mtx);
  }
  cv.notify_one();
}

void TaskQueue::sync(size_t allow_n_pending) {
  std::unique_lock<std::mutex> lock(mtx);
  cv.wait(lock, [&] {
    return pending.load(std::memory_order_acquire) <= allow_n_pending
        || done.load(std::memory_order_acquire);
  });
}

void TaskQueue::worker() {
  Node* curr = head.load(std::memory_order_relaxed);
  while (!done.load(std::memory_order_acquire)) {
    Node* next = curr->next.load(std::memory_order_acquire);
    if (next) {
      const auto work_start = KTCpuExpertProfile::enabled() ? KTCpuExpertProfile::now_ns() : 0;
      if (work_start) KTCpuExpertProfile::add(KTCpuExpertProfile::queue_delay_ns, work_start - next->enqueue_ns);
      if (next->raw_task) {
        next->raw_task(next->raw_context);
      } else if (next->task) {
        next->task();
      }
      if (work_start) {
        KTCpuExpertProfile::add(KTCpuExpertProfile::worker_execution_ns,
                                KTCpuExpertProfile::now_ns() - work_start);
      }
      release_node(curr);
      curr = next;
      head.store(curr, std::memory_order_release);
      {
        std::lock_guard<std::mutex> lock(mtx);
        pending.fetch_sub(1, std::memory_order_acq_rel);
      }
      cv.notify_all();
      KTCpuExpertProfile::finish_job();
    } else {
      std::unique_lock<std::mutex> lock(mtx);
      cv.wait(lock, [&] {
        return curr->next.load(std::memory_order_acquire) != nullptr
            || done.load(std::memory_order_acquire);
      });
    }
  }
}
