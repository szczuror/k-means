#pragma once

#include <chrono>
#include <cstdio>

class Timer {
public:
    Timer() : start_(std::chrono::steady_clock::now()) {}
    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_;
};

class Phase {
public:
    explicit Phase(const char* title) {
        std::printf("%s ...\n", title);
        std::fflush(stdout);
    }
    void finish(const char* done) const {
        std::printf("%s, time: %.3f seconds\n\n", done, timer_.seconds());
        std::fflush(stdout);
    }

private:
    Timer timer_;
};
