// gzip-NCD k-NN baseline in C++ (Jiang et al., Findings of ACL 2023), for a fair
// speed comparison with zmknn. Same definitions as py/ncd_knn.py:
//   C(s) = length of gzip(s) at level 9 (10-byte header + raw deflate + 8-byte trailer)
//   C(xy) = C(x + ' ' + y), NCD = (C(xy) - min(Cx,Cy)) / max(Cx,Cy)
// Neighbours are ranked by (NCD, train index). zlib is loaded at run time from
// zlib1.dll next to the executable (no import library needed).
//
// Usage: ncdknn train.bin query.bin k out_prefix [--threads T] [--level L]
// Writes out_prefix.gzip.txt ("%.17g %d" pairs per query) and prints key=value stats.
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <omp.h>
#include <zlib.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace std;

typedef int(ZEXPORT* pDeflateInit2)(z_streamp, int, int, int, int, int, const char*, int);
typedef int(ZEXPORT* pDeflate)(z_streamp, int);
typedef int(ZEXPORT* pDeflateEnd)(z_streamp);
typedef int(ZEXPORT* pDeflateReset)(z_streamp);
typedef uLong(ZEXPORT* pDeflateBound)(z_streamp, uLong);
typedef const char*(ZEXPORT* pZlibVersion)(void);

static pDeflateInit2 zInit2;
static pDeflate zDeflate;
static pDeflateEnd zEnd;
static pDeflateReset zReset;
static pDeflateBound zBound;
static pZlibVersion zVersion;

static void loadZlib() {
#ifdef _WIN32
    char path[MAX_PATH];
    GetModuleFileNameA(NULL, path, MAX_PATH);
    string p(path);
    p = p.substr(0, p.find_last_of("\\/") + 1) + "zlib1.dll";
    HMODULE h = LoadLibraryA(p.c_str());
#define ZSYM(name) GetProcAddress(h, name)
#else
    string p = "libz.so.1";  // the system zlib
    void* h = dlopen(p.c_str(), RTLD_NOW);
#define ZSYM(name) dlsym(h, name)
#endif
    if (!h) { fprintf(stderr, "cannot load %s\n", p.c_str()); exit(1); }
    zInit2 = (pDeflateInit2)ZSYM("deflateInit2_");
    zDeflate = (pDeflate)ZSYM("deflate");
    zEnd = (pDeflateEnd)ZSYM("deflateEnd");
    zReset = (pDeflateReset)ZSYM("deflateReset");
    zBound = (pDeflateBound)ZSYM("deflateBound");
    zVersion = (pZlibVersion)ZSYM("zlibVersion");
    if (!zInit2 || !zDeflate || !zEnd || !zReset || !zBound || !zVersion) {
        fprintf(stderr, "missing zlib symbols\n");
        exit(1);
    }
}

static vector<string> readDocs(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    uint32_t n;
    fread(&n, 4, 1, f);
    vector<string> d(n);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t L;
        fread(&L, 4, 1, f);
        d[i].resize(L);
        if (L) fread(&d[i][0], 1, L, f);
    }
    fclose(f);
    return d;
}

// One deflate stream per thread, reset between inputs (as zlib.compress would init/end).
struct Gz {
    z_stream s;
    vector<unsigned char> out;
    explicit Gz(int level) {
        memset(&s, 0, sizeof(s));
        // windowBits 31 = gzip wrapper (10-byte header + 8-byte trailer), memLevel 8 as zlib.compress.
        if (zInit2(&s, level, Z_DEFLATED, 31, 8, Z_DEFAULT_STRATEGY, ZLIB_VERSION, (int)sizeof(z_stream)) != Z_OK) {
            fprintf(stderr, "deflateInit2 failed\n");
            exit(1);
        }
        out.resize(1 << 16);
    }
    ~Gz() { zEnd(&s); }
    size_t len(const unsigned char* a, size_t na, const unsigned char* b = nullptr, size_t nb = 0) {
        zReset(&s);
        size_t need = zBound(&s, (uLong)(na + nb)) + 64;
        if (out.size() < need) out.resize(need);
        s.next_out = out.data();
        s.avail_out = (uInt)out.size();
        s.next_in = (Bytef*)a;
        s.avail_in = (uInt)na;
        int fl = b ? Z_NO_FLUSH : Z_FINISH;
        int r = zDeflate(&s, fl);
        if (b) {
            s.next_in = (Bytef*)b;
            s.avail_in = (uInt)nb;
            r = zDeflate(&s, Z_FINISH);
        }
        if (r != Z_STREAM_END) { fprintf(stderr, "deflate error %d\n", r); exit(1); }
        return s.total_out;
    }
};

struct Res { double d; int idx; };
static inline bool lessRes(const Res& a, const Res& b) { return a.d < b.d || (a.d == b.d && a.idx < b.idx); }

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: ncdknn train.bin query.bin k out_prefix [--threads T] [--level L]\n");
        return 1;
    }
    int k = atoi(argv[3]);
    string outp = argv[4];
    int threads = omp_get_max_threads(), level = 9;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--level") && i + 1 < argc) level = atoi(argv[++i]);
    }
    loadZlib();
    omp_set_num_threads(threads);
    vector<string> train = readDocs(argv[1]), query = readDocs(argv[2]);
    int n = (int)train.size(), m = (int)query.size();

    auto t0 = chrono::steady_clock::now();
    vector<double> cy(n);
#pragma omp parallel
    {
        Gz g(level);
#pragma omp for schedule(dynamic, 256)
        for (int i = 0; i < n; i++) cy[i] = (double)g.len((const unsigned char*)train[i].data(), train[i].size());
    }
    double prepSec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();

    vector<vector<Res>> res(m);
    vector<double> qsec(m);
    auto t1 = chrono::steady_clock::now();
#pragma omp parallel
    {
        Gz g(level);
        string xs;
#pragma omp for schedule(dynamic, 1)
        for (int q = 0; q < m; q++) {
            auto tq = chrono::steady_clock::now();
            xs = query[q] + " ";
            const unsigned char* xp = (const unsigned char*)query[q].data();
            double cx = (double)g.len(xp, query[q].size());
            vector<Res>& top = res[q];
            top.clear();
            for (int i = 0; i < n; i++) {
                double cxy = (double)g.len((const unsigned char*)xs.data(), xs.size(),
                                           (const unsigned char*)train[i].data(), train[i].size());
                double d = (cxy - min(cx, cy[i])) / max(cx, cy[i]);
                Res r{d, i};
                if ((int)top.size() < k) {
                    top.insert(upper_bound(top.begin(), top.end(), r, lessRes), r);
                } else if (lessRes(r, top.back())) {
                    top.pop_back();
                    top.insert(upper_bound(top.begin(), top.end(), r, lessRes), r);
                }
            }
            qsec[q] = chrono::duration<double>(chrono::steady_clock::now() - tq).count();
        }
    }
    double runSec = chrono::duration<double>(chrono::steady_clock::now() - t1).count();

    FILE* f = fopen((outp + ".gzip.txt").c_str(), "w");
    for (int q = 0; q < m; q++) {
        for (auto& r : res[q]) fprintf(f, "%.17g %d ", r.d, r.idx);
        fprintf(f, "\n");
    }
    fclose(f);
    double sumq = 0;
    for (double s : qsec) sumq += s;
    printf("zlib=%s\nlevel=%d\nthreads=%d\nn_train=%d\nn_query=%d\nprep_sec=%.3f\ngzip_sec=%.3f\ngzip_thread_sec=%.3f\n",
           zVersion(), level, threads, n, m, prepSec, runSec, sumq);
    return 0;
}
