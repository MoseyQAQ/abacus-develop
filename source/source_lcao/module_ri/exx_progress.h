#ifndef ABACUS_EXX_PROGRESS_H
#define ABACUS_EXX_PROGRESS_H

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

// Count completed work, not elapsed time. The caller serializes updates.
// Only the normal return path prints 100%, even if the last task throws.
class ExxProgress
{
  public:
    ExxProgress(const char* label, std::size_t total, bool enabled = true)
        : label_(label), total_(total), enabled_(enabled)
    {
        if (enabled_)
        {
            print(0);
        }
    }

    void advance()
    {
        if (!enabled_ || total_ == 0)
        {
            return;
        }
        ++done_;
        const std::size_t tenth = done_ * 10 / total_;
        if (tenth > last_ && tenth < 10)
        {
            last_ = tenth;
            print(tenth);
        }
    }

    void finish() const
    {
        if (enabled_)
        {
            print(10);
        }
    }

  private:
    using Clock = std::chrono::steady_clock;
    const Clock::time_point start_ = Clock::now();
    const char* label_;
    const std::size_t total_;
    const bool enabled_;
    std::size_t done_ = 0;
    std::size_t last_ = 0;

    void print(std::size_t tenth) const
    {
        const double seconds = std::chrono::duration<double>(Clock::now() - start_).count();
        std::ostringstream line;
        line << " EXX " << label_ << " [" << std::string(2 * tenth, '#')
             << std::string(20 - 2 * tenth, '-') << "] " << std::setw(3) << 10 * tenth
             << "%  elapsed " << std::fixed << std::setprecision(1) << seconds << 's';
        if (tenth > 0 && tenth < 10)
        {
            line << "  ETA ~" << seconds * (total_ - done_) / done_ << 's';
        }
        std::cout << line.str() << std::endl;
    }
};

#endif
