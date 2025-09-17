#pragma once
#include <vector>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <future>
#include <atomic>

// A simple ThreadPool implementation to manage a fixed number of threads
class ThreadPool {
public:
    explicit ThreadPool(size_t n_threads);
    ~ThreadPool();

    template<class F, class... Args>
    auto enqueue(F&& f, Args&&... args)
        -> std::future<typename std::invoke_result<F, Args...>::type>;

private:
    std::vector<std::thread> workers;                       // Worker threads
    std::queue<std::function<void()>> tasks;                // Task queue

    std::mutex queue_mutex;                                 // Mutex for task queue
    std::condition_variable condition;                      // Condition variable for notifying threads
    std::atomic<bool> stop;                                 // Flag to signal pool shutdown
};

// Constructor: creates and starts the worker threads
inline ThreadPool::ThreadPool(size_t n_threads) : stop(false) {
    for (size_t i = 0; i < n_threads; ++i)
        workers.emplace_back([this] {
            while (true) {
                std::function<void()> task;
                {
                    // Lock the queue to check for available tasks
                    std::unique_lock<std::mutex> lock(this->queue_mutex);

                    // Wait until there's a task or the pool is stopping
                    this->condition.wait(lock, [this] { 
                        return this->stop || !this->tasks.empty(); 
                    });

                    // If stopping and no tasks left, exit the thread
                    if (this->stop && this->tasks.empty())
                        return;

                    // Fetch next task
                    task = std::move(this->tasks.front());
                    this->tasks.pop();
                }
                // Execute the task
                task();
            }
        });
}

// Destructor: signals all threads to finish and joins them
inline ThreadPool::~ThreadPool() {
    stop = true;
    // Wake up all waiting threads
    condition.notify_all();
    // Wait for threads to finish
    for (std::thread &worker : workers)
        worker.join();
}

// Enqueue a task with arbitrary function and arguments and return a future for its result
template<class F, class... Args>
auto ThreadPool::enqueue(F&& f, Args&&... args)
    -> std::future<typename std::invoke_result<F, Args...>::type> {
    using return_type = typename std::invoke_result<F, Args...>::type;

    // Wrap the task in a packaged_task to capture its return value
    auto task = std::make_shared<std::packaged_task<return_type()>>(
        std::bind(std::forward<F>(f), std::forward<Args>(args)...)
    );

    std::future<return_type> res = task->get_future();
    {
        std::unique_lock<std::mutex> lock(queue_mutex);

        // Prevent adding tasks after shutdown
        if (stop)
            throw std::runtime_error("enqueue on stopped ThreadPool");

        // Add the task to the queue
        tasks.emplace([task]() { (*task)(); });
    }
    // Notify one thread that a new task is available
    condition.notify_one();
    return res;
}
