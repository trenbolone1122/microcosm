// Image output: scene-linear half-float EXR (ZIP) and 8/16-bit binary PPM. Needs zlib only (link -lz -pthread).
// Both writers are thread-safe, return false on any failure, and publish the file with a rename, so a file that
// exists under its final name is always complete. Pipes and device files are written to directly.
#pragma once
#include <zlib.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace imgio {

// Runs fn(0..n-1) on up to MICRO_THREADS (default 8) threads, the caller included. fn must not throw.
template <class F> inline void parallel(int n, F&& fn) {
  int nt = int(std::min(8u, std::max(1u, std::thread::hardware_concurrency())));
  if (const char* e = std::getenv("MICRO_THREADS")) nt = std::clamp(std::atoi(e), 1, 256);
  std::atomic<int> next{0};
  auto work = [&] { for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) fn(i); };
  std::vector<std::thread> th;
  try { th.reserve(size_t(nt)); for (int k = 1; k < std::min(nt, n); k++) th.emplace_back(work); } catch (...) {}  // fewer threads is fine
  work();
  for (auto& t : th) t.join();
}

// Output file that appears under its real name only after commit() succeeds.
class File {
  std::string path_, part_; FILE* f_ = nullptr; bool ok_ = false;
 public:
  explicit File(const std::string& path) : path_(path) {
    static std::atomic<unsigned> serial{0};
    std::error_code ec; auto st = std::filesystem::symlink_status(path, ec).type();
    bool direct = st != std::filesystem::file_type::not_found && st != std::filesystem::file_type::regular;
    if (!direct) part_ = path + ".part" + std::to_string(size_t(std::hash<std::thread::id>{}(std::this_thread::get_id())) % 1000003u) + "_" + std::to_string(serial++);
    f_ = std::fopen((direct ? path_ : part_).c_str(), "wb"); ok_ = f_ != nullptr;
  }
  File(const File&) = delete; File& operator=(const File&) = delete;
  void put(const void* p, size_t n) { if (ok_ && n) ok_ = std::fwrite(p, 1, n, f_) == n; }
  bool commit() {
    if (f_) { ok_ = (std::fclose(f_) == 0) && ok_; f_ = nullptr; }
    if (ok_ && !part_.empty()) { ok_ = std::rename(part_.c_str(), path_.c_str()) == 0; if (ok_) part_.clear(); }
    return ok_;
  }
  ~File() { if (f_) std::fclose(f_); if (!part_.empty()) std::remove(part_.c_str()); }
};

// IEEE half, round to nearest even. NaN becomes 0 and overflow/infinity the largest half, so files stay finite.
inline uint16_t toHalf(float v) {
  uint32_t u = std::bit_cast<uint32_t>(v), s = (u >> 16) & 0x8000u; u &= 0x7fffffffu;
  if (u > 0x7f800000u) return 0;
  if (u >= 0x477ff000u) return uint16_t(s | 0x7bffu);
  if (u < 0x38800000u) {  // subnormal half: let the FPU align and round
    float f = std::bit_cast<float>(u) + .5f; return uint16_t(s | (std::bit_cast<uint32_t>(f) - 0x3f000000u));
  }
  uint32_t r = u - 0x38000000u; r += 0xfffu + ((r >> 13) & 1u);
  return uint16_t(s | (r >> 13));
}

// 64x64 void-and-cluster blue-noise ranks (Ulichney 1993), a permutation of 0..4095 that tiles seamlessly.
inline const std::vector<uint16_t>& blueNoise() {
  static const std::vector<uint16_t> tile = [] {
    constexpr int N = 64, M = N * N, K = M / 10;
    std::vector<float> g(M), e(M, 0.f); std::vector<uint8_t> on(M, 0); std::vector<uint16_t> rank(M, 0);
    for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
      int a = std::min(x, N - x), b = std::min(y, N - y); g[size_t(y * N + x)] = std::exp(-float(a * a + b * b) / (2 * 1.9f * 1.9f));
    }
    auto flip = [&](int p, float s) {
      on[size_t(p)] = s > 0; int px = p % N, py = p / N;
      for (int y = 0; y < N; y++) { const float* r = &g[size_t(((y - py) & (N - 1)) * N)]; float* d = &e[size_t(y * N)]; for (int x = 0; x < N; x++) d[x] += s * r[(x - px) & (N - 1)]; }
    };
    auto cluster = [&] { int b = -1; for (int i = 0; i < M; i++) if (on[size_t(i)] && (b < 0 || e[size_t(i)] > e[size_t(b)])) b = i; return b; };
    auto hole = [&] { int b = -1; for (int i = 0; i < M; i++) if (!on[size_t(i)] && (b < 0 || e[size_t(i)] < e[size_t(b)])) b = i; return b; };
    uint32_t s = 0x2545f491u;
    for (int k = 0; k < K;) { s = s * 747796405u + 2891336453u; int p = int((s >> 13) % uint32_t(M)); if (!on[size_t(p)]) { flip(p, 1); k++; } }
    for (int it = 0; it < 4 * M; it++) { int c = cluster(); flip(c, -1); int h = hole(); flip(h, 1); if (h == c) break; }
    auto e0 = e; auto on0 = on;
    for (int r = K - 1; r >= 0; r--) { int c = cluster(); rank[size_t(c)] = uint16_t(r); flip(c, -1); }
    e = e0; on = on0;
    for (int r = K; r < M; r++) { int h = hole(); rank[size_t(h)] = uint16_t(r); flip(h, 1); }
    return rank;
  }();
  return tile;
}

}  // namespace imgio

// rgba: 4 floats per pixel, linear Rec.709, top row first. Writes R, G, B as half floats, ZIP compressed.
inline bool writeExr(const std::string& path, int w, int h, const float* rgba) {
  if (w <= 0 || h <= 0 || !rgba || w > (1 << 24) || h > (1 << 24)) return false;
  try {
    constexpr int kRows = 16;  // scanlines per ZIP chunk
    const size_t rowBytes = size_t(w) * 6; const int nb = (h + kRows - 1) / kRows;
    if (rowBytes * kRows > 0x7fffffffu) return false;
    std::vector<unsigned char> hd;
    auto le = [](std::vector<unsigned char>& o, uint64_t v, int n) { for (int i = 0; i < n; i++) o.push_back((unsigned char)(v >> (8 * i))); };
    auto str = [&](const char* s) { hd.insert(hd.end(), s, s + std::strlen(s) + 1); };
    auto attr = [&](const char* n, const char* t, int size) { str(n); str(t); le(hd, uint32_t(size), 4); };
    auto f32 = [&](float v) { le(hd, std::bit_cast<uint32_t>(v), 4); };
    le(hd, 20000630u, 4); le(hd, 2, 4);
    attr("channels", "chlist", 3 * 18 + 1);
    for (const char* c : {"B", "G", "R"}) { str(c); le(hd, 1, 4); le(hd, 0, 4); le(hd, 1, 4); le(hd, 1, 4); }  // HALF, not perceptual, 1x1
    le(hd, 0, 1);
    attr("chromaticities", "chromaticities", 32); for (float v : {.64f, .33f, .30f, .60f, .15f, .06f, .3127f, .3290f}) f32(v);
    attr("compression", "compression", 1); le(hd, 3, 1);  // ZIP_COMPRESSION
    for (const char* n : {"dataWindow", "displayWindow"}) { attr(n, "box2i", 16); le(hd, 0, 8); le(hd, uint32_t(w - 1), 4); le(hd, uint32_t(h - 1), 4); }
    attr("lineOrder", "lineOrder", 1); le(hd, 0, 1);
    attr("pixelAspectRatio", "float", 4); f32(1);
    attr("screenWindowCenter", "v2f", 8); f32(0); f32(0);
    attr("screenWindowWidth", "float", 4); f32(1);
    le(hd, 0, 1);

    std::vector<std::vector<unsigned char>> chunk(static_cast<size_t>(nb)); std::atomic<bool> ok{true};
    imgio::parallel(nb, [&](int b) {
      try {
        const int y0 = b * kRows, ny = std::min(kRows, h - y0); const size_t n = rowBytes * size_t(ny), half = (n + 1) / 2;
        // EXR's ZIP filter: low bytes then high bytes, each stored as a difference from its predecessor
        std::vector<unsigned char> raw(n), t(n);
        for (int y = 0; y < ny; y++) {
          const float* s = rgba + size_t(y0 + y) * size_t(w) * 4; unsigned char* d = raw.data() + rowBytes * size_t(y);
          for (int c = 2; c >= 0; c--) for (int x = 0; x < w; x++, d += 2) { uint16_t q = imgio::toHalf(s[size_t(x) * 4 + size_t(c)]); d[0] = (unsigned char)q; d[1] = (unsigned char)(q >> 8); }
        }
        for (size_t i = 0; i < n / 2; i++) { t[i] = raw[2 * i]; t[half + i] = raw[2 * i + 1]; }
        for (size_t i = n - 1; i > 0; i--) t[i] = (unsigned char)(t[i] - t[i - 1] + 128);
        uLongf cn = compressBound(uLong(n)); auto& o = chunk[size_t(b)]; o.resize(8 + size_t(cn));
        if (compress2(o.data() + 8, &cn, t.data(), uLong(n), 4) != Z_OK) { ok = false; return; }
        if (size_t(cn) >= n) { cn = uLongf(n); std::memcpy(o.data() + 8, raw.data(), n); }  // incompressible chunks are stored raw
        for (int i = 0; i < 4; i++) { o[size_t(i)] = (unsigned char)(uint32_t(y0) >> (8 * i)); o[size_t(4 + i)] = (unsigned char)(uint32_t(cn) >> (8 * i)); }
        o.resize(8 + size_t(cn));
      } catch (...) { ok = false; }
    });
    if (!ok) return false;
    uint64_t at = hd.size() + size_t(nb) * 8;
    for (auto& c : chunk) { le(hd, at, 8); at += c.size(); }
    imgio::File f(path); f.put(hd.data(), hd.size());
    for (auto& c : chunk) f.put(c.data(), c.size());
    return f.commit();
  } catch (...) { return false; }
}

// rgb: 3 display-encoded uint16 per pixel, top row first. bits = 16 is lossless big-endian. bits = 8 rounds up or down by
// a fixed blue-noise threshold to avoid banding: always less than 1 level from the true value, and the pattern is tied to
// the pixel position, so it never moves or flickers between frames. The mean is exact at every level, black stays 0,
// white stays 255 and neutral greys stay neutral.
inline bool writePpm(const std::string& path, int w, int h, const uint16_t* rgb, int bits) {
  if (w <= 0 || h <= 0 || !rgb || (bits != 8 && bits != 16)) return false;
  try {
    const size_t rn = size_t(w) * 3, bpp = bits == 16 ? 2 : 1; std::vector<unsigned char> out(rn * bpp * size_t(h));
    const uint16_t* tile = bits == 8 ? imgio::blueNoise().data() : nullptr;
    constexpr int kBand = 32;
    imgio::parallel((h + kBand - 1) / kBand, [&](int b) {
      for (int y = b * kBand, e = std::min(h, y + kBand); y < e; y++) {
        const uint16_t* s = rgb + rn * size_t(y); unsigned char* d = out.data() + rn * bpp * size_t(y);
        if (bits == 16) { for (size_t i = 0; i < rn; i++) { d[2 * i] = (unsigned char)(s[i] >> 8); d[2 * i + 1] = (unsigned char)s[i]; } continue; }
        const uint16_t* r = tile + size_t(y & 63) * 64;
        for (int x = 0; x < w; x++) {
          uint32_t t = ((2u * r[x & 63] + 1u) * 65535u) >> 13;  // threshold in (0, 65535)
          for (int c = 0; c < 3; c++) d[3 * x + c] = (unsigned char)((s[3 * x + c] * 255u + t) / 65535u);
        }
      }
    });
    char head[64]; int hn = std::snprintf(head, sizeof head, "P6\n%d %d\n%d\n", w, h, bits == 16 ? 65535 : 255);
    imgio::File f(path); f.put(head, size_t(hn)); f.put(out.data(), out.size());
    return f.commit();
  } catch (...) { return false; }
}
