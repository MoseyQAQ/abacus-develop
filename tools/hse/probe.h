#ifndef ABACUS_HSE_PHASE_PROBE_H
#define ABACUS_HSE_PHASE_PROBE_H

// 仅供独立的 probe 构建。每个进程单独写文件，无跨进程同步。
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include <stdexcept>
#include <cuda_runtime_api.h>

namespace HseProbe
{
inline double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline std::string prefix()
{
    const char* rank = std::getenv("OMPI_COMM_WORLD_RANK");
    if (!rank) throw std::runtime_error("Missing OpenMPI rank");
    return std::string("phase-") + rank;
}

inline FILE* log_file()
{
    static FILE* file = std::fopen((prefix()+".log").c_str(), "w");
    if (!file) throw std::runtime_error("Cannot open probe log");
    return file;
}

// 只在初始化各阶段边界采样。容器没有暴露作业 cgroup 时仍记录 RSS。
inline void memory(const std::string& name)
{
    const double time = now();
    unsigned long long current = 0;
    unsigned long long rss = 0;
    const char* path = std::getenv("HSE_PROBE_MEMORY");
    if (path)
    {
        if (FILE* file = std::fopen(path,"r"))
        {
            if (std::fscanf(file,"%llu",&current) != 1) current = 0;
            std::fclose(file);
        }
    }
    if (FILE* file = std::fopen("/proc/self/status","r"))
    {
        char line[256];
        while (std::fgets(line,sizeof(line),file))
            if (std::sscanf(line,"VmRSS: %llu",&rss) == 1) break;
        std::fclose(file);
    }
    static FILE* out = std::fopen((prefix()+"-memory.log").c_str(),"w");
    if (!out) throw std::runtime_error("Cannot open probe memory log");
    std::fprintf(out,"%s %.7f %llu %llu\n",name.c_str(),time,current,rss);
    std::fflush(out);
}

// 异步线程的时间区间用于与主线程对齐，不能相加得到墙钟。
inline void trace(const char* tag, int peer, double start, std::size_t bytes)
{
    const double stop = now();
    std::fprintf(log_file(),"span %s %d %.7f %.7f %zu\n",tag,peer,start,stop,bytes);
}

struct Record
{
    double seconds = 0;
    double device = 0;
    unsigned count = 0;
};

struct State
{
    std::map<std::string,Record> rows;
    const char* active = nullptr;
    double previous = 0;
    int step = 0;

    void select(const char* name)
    {
        const double t = now();
        if (active) rows[active].seconds += t-previous;
        previous = t;
        active = name;
    }
};

inline State& state()
{
    static thread_local State value;
    return value;
}

class Scope
{
    const char* parent;
  public:
    explicit Scope(const char* name) : parent(state().active)
    {
        if (std::strcmp(name,"sync")==0 && parent)
        {
            if (std::strcmp(parent,"diag1")==0) name = "sync.diag1";
            if (std::strcmp(parent,"diag2")==0) name = "sync.diag2";
            if (std::strcmp(parent,"cross1")==0) name = "sync.cross1";
            if (std::strcmp(parent,"cross2")==0) name = "sync.cross2";
        }
        next(name);
    }
    void next(const char* name)
    {
        state().select(name);
        ++state().rows[name].count;
    }
    ~Scope() { state().select(parent); }
};

class Window
{
    const char* tag;
    double start;
  public:
    explicit Window(const char* name) : tag(name), start(now())
    {
        if (state().active) throw std::runtime_error("Nested probe windows");
        state().rows.clear();
        state().select(tag);
    }
    ~Window()
    {
        State& s = state();
        s.select(nullptr);
        const double end = s.previous;
        FILE* log = log_file();
        std::fprintf(log,"window %s %d %.7f %.7f\n",tag,s.step,start,end);
        for (const std::pair<const std::string,Record>& row : s.rows)
        {
            std::fprintf(log,"row %s %.7f %.7f %u\n",row.first.c_str(),row.second.seconds,
                         row.second.device,row.second.count);
        }
        std::fflush(log);
    }
};

// 事件只在已有同步点读出，设备时间与主机时间单列。
class Events
{
    cudaEvent_t first;
    cudaEvent_t last;
    cudaStream_t stream;
    static void check(cudaError_t status)
    {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
  public:
    explicit Events(void* queue) : stream(static_cast<cudaStream_t>(queue))
    {
        check(cudaEventCreate(&first));
        check(cudaEventCreate(&last));
        check(cudaEventRecord(first,stream));
    }
    void stop() { check(cudaEventRecord(last,stream)); }
    void collect(const char* name)
    {
        float ms = 0;
        check(cudaEventElapsedTime(&ms,first,last));
        state().rows[name].device += ms * 0.001;
    }
    ~Events()
    {
        cudaEventDestroy(first);
        cudaEventDestroy(last);
    }
};

// 135 原子、3³ 网格。以实际输入键生成紧凑的块大小表，离线求交并集。
template<class Blocks>
void keys(const char* name,const Blocks& blocks)
{
    Scope sample("probe.keys");
    std::vector<std::uint16_t> sizes(135*135*27,0);
    std::size_t count = 0;
    std::size_t bytes = 0;
    for (const typename Blocks::value_type& row : blocks)
    {
        for (const typename Blocks::mapped_type::value_type& x : row.second)
        {
            std::size_t slot = row.first * 135 + x.first.first;
            for (const int c : x.first.second) slot = slot*3 + (c+3)%3;
            const std::size_t length = x.second.data->size() * sizeof(*x.second.ptr());
            if (length>65535 || !length || sizes.at(slot)) throw std::runtime_error("Invalid probe key");
            sizes[slot] = length;
            bytes += length;
            ++count;
        }
    }
    const std::string path = prefix()+"-"+std::to_string(state().step)+"-"+name+".bin";
    FILE* out = std::fopen(path.c_str(),"wb");
    if (!out) throw std::runtime_error("Cannot save block sizes");
    const std::size_t written = std::fwrite(sizes.data(),sizeof(std::uint16_t),sizes.size(),out);
    if (std::fclose(out) || written != sizes.size()) throw std::runtime_error("Short probe write");
    std::fprintf(log_file(),"keys %s %d %zu %zu\n",name,state().step,count,bytes);
}
}
#endif
