/**
 * @Description :
 * @Author    : chenht2022
 * @Date     : 2024-07-16 10:43:18
 * @Version   : 1.0.0
 * @LastEditors : chenht
 * @LastEditTime : 2024-10-09 11:08:07
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#ifndef CPUINFER_TASKQUEUE_H
#define CPUINFER_TASKQUEUE_H

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <memory>
#include <queue>
#include <thread>
#include <vector>

class TaskQueue {
 public:
  TaskQueue();
  ~TaskQueue();

  void enqueue(std::function<void()>);
  void enqueue_raw(void (*task)(void*), void* context);

  void sync(size_t allow_n_pending);

 private:
  struct Node {
    std::function<void()> task;
    void (*raw_task)(void*) = nullptr;
    void* raw_context = nullptr;
    bool pooled = false;
    unsigned long long enqueue_ns = 0;
    std::atomic<Node*> next;
    Node() : task(nullptr), next(nullptr) {}
    Node(const std::function<void()>& t) : task(t), next(nullptr) {}
  };

  static constexpr size_t kNodePoolSize = 256;

  std::atomic<Node*> head;
  std::atomic<Node*> tail;
  std::atomic<bool> done;
  std::atomic<size_t> pending;
  std::thread workerThread;
  std::mutex mtx;
  std::condition_variable cv;
  std::unique_ptr<Node[]> node_pool;
  std::vector<Node*> free_nodes;
  std::mutex node_pool_mtx;

  void worker();
  Node* acquire_node();
  void release_node(Node* node);
  void push_node(Node* node);
};

#endif
