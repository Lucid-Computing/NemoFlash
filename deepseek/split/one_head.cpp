// Bounded-memory public master for split.one_head. Same deal, order, DIF and tree as cpu/commit.cpp.
// The Mac cannot hold all encoded rows. Feed the original leaf hash in groups of eight rows (128 bytes).
#include "../cpu/hash.h"
#include <cstdio>
#include <iostream>
#include <thread>

[[noreturn]] void fail(const string& why, int code) { std::cerr << why << '\n'; std::exit(code); }

static int threads;
template <class Func> void parallel(i64 n, Func f) {
  vector<std::thread> pool;
  const int count = std::min<i64>(n, threads);
  for (int t = 0; t < count; ++t)
    pool.emplace_back([=, &f] { for (i64 i = t*n/count; i < (t+1)*n/count; ++i) f(i); });
  for (auto& worker : pool) worker.join();
}

using Digest = std::array<char, 32>;
static_assert(sizeof(F) == 16 && sizeof(Digest) == 32 && std::endian::native == std::endian::little);

int main(int argc, char** argv) {
  if (argc != 10) fail("expected cards rows width n tails label salt frame threads");
  auto arg = [&](int i) { return std::stoll(argv[i]); };
  const i64 cards = arg(1), rows = arg(2), width = arg(3), n = arg(4), tails = arg(5), label = arg(6), salt = arg(7);
  const string frame = argv[8], key(32, 2);
  threads = arg(9);
  if ((cards != 2 && cards != 8) || rows < 1 || rows > 1024 || n <= 0 || (n & (n-1)) || n > (1<<27) ||
      tails < 16 || tails % 4 || width <= 0 || width*cards*4 + tails > n || threads < 1 || threads > 64)
    fail("unsupported master");
  plain_keys.insert(key);  // deterministic --test-keys, an empty first-table directory
  const i64 count = cards * rows, length = tails + cards*4*width;
  vector<uint16_t> raw(cards*count*width);
  for (size_t i = 0, m; i < raw.size(); i += m) {
    m = std::min<size_t>(raw.size()-i, 1<<22);
    if (std::fread(raw.data()+i, 2, m, stdin) != m) fail("short public input");
  }
  if (std::getc(stdin) != EOF || std::ferror(stdin)) fail("wrong public input length");

  // Row j in a leaf is row j / cards on card j % cards. Each source card contributes four limbs.
  auto coefficients = [&](i64 j, vector<F>& a) {
    std::fill(a.begin(), a.end(), F{});
    i64 card = j % cards, r = j / cards;
    for (i64 i = 0; i < tails; i += 4) {
      auto x = four_elements(key, label, card, (r*tails+i)/4);
      for (int l = 0; l < 4; ++l) a[i+l].v = x[l];
    }
    for (i64 c = 0; c < cards; ++c) {
      auto from = raw.data() + (c*count + card*rows + r)*width;
      for (i64 i = 0; i < width; ++i) {
        int word = from[i], shift = std::max(word >> 7 & 255, 1) - 1;
        i128 value = i128(word % 32768 - 128*shift) << (shift%64);
        a[tails + (c*4 + shift/64)*width + i] = F(word >> 15 ? -value : value);
      }
    }
  };

  vector<Digest> hashes(n);
  {
    vector<blake2b_state> states(n);
    vector<F> roots(n);
    F w = root_of_unity(n);
    roots[n/2] = 1;
    for (i64 i = n/2 + 1; i < n; ++i) roots[i] = roots[i-1] * w;
    // Store each level contiguously to avoid long strides through a large power table.
    for (i64 i = n/2 - 1; i; --i) roots[i] = roots[i*2];
    const i64 group = threads <= 8 || n > (1<<26) ? 8 : 16;
    vector<vector<F>> encoded(std::min(count, group));
    for (i64 start = 0; start < count; start += group) {
      const i64 size = std::min(count - start, group);
      parallel(size, [&](i64 row) {
        auto& a = encoded[row];
        a.resize(n);
        coefficients(start + row, a);
        for (i64 half = n/2; half; half /= 2)
          for (i64 block = 0; block < n; block += 2*half)
            for (i64 j = 0; j < half; ++j) {
              F x = a[block + j], y = a[block + half + j];
              a[block + j] = x + y;
              a[block + half + j] = (x - y) * roots[half+j];
            }
      });

      parallel(n, [&](i64 i) {
        auto& s = states[i];
        if (!start) {
          memcpy(s.h, blake2b_IV, sizeof s.h);
          s.h[0] ^= BLAKE2B_OUTBYTES | 1 << 16 | 1 << 24;
        }
        char block[256] = {};
        i64 used = 0;
        for (i64 r = 0; r < size; ++r) {
          memcpy(block + used, &encoded[r][i], 16);
          used += 16;
          if (used == 128) {
            s.t0 += 128;
            blake2b_compress(s, block);
            used = 0;
          }
        }
        if (start + size != count) return;
        // salted_leaf(leaf salt, column, i, 1) always has an even payload before the LEAF tag.
        string end = secret_block(key, salt, 0, i).substr(0, 32) + little(4,i) + little(2,1) + little(1,LEAF);
        end.copy(block + used, end.size());
        used += end.size();
        s.t0 += used;
        memset(block + used, 0, sizeof block - used);
        if (used > 128) {
          s.t0 -= used - 128;
          blake2b_compress(s, block);
          s.t0 += used - 128;
        }
        s.f0 = ~u64(0);
        blake2b_compress(s, block + (used > 128 ? 128 : 0));
        memcpy(hashes[i].data(), s.h, 32);
      });
      if (count > group) std::cerr << "public master " << start+size << '/' << count << " rows\n";
    }
  }

  while (hashes.size() > 1) {
    vector<Digest> next(hashes.size()/2);
    parallel(next.size(), [&](i64 i) { H(bytes_of(hashes.data()+2*i, 2)).copy(next[i].data(),32); });
    hashes.swap(next);
  }
  string root = bytes_of(hashes.data());
  Transcript fresh;
  fresh.chain("sample2", root + frame);
  string sample = H(fresh.s + little(8,0), SAMPLE);
  vector<F> answers(2*count);
  parallel(count, [&](i64 j) {
    vector<F> row(length);
    coefficients(j, row);
    std::fill_n(row.begin(), tails-16, F{});
    for (int k = 0; k < 2; ++k) {
      F z = F::reduce(item<u128>(sample, k)), value;
      for (i64 i = length; i--;) value = value*z + row[i];
      answers[k*count+j] = value;
    }
  });
  std::cout << little(8,cards) + little(8,rows) + little(8,n) + little(8,tails)
            + secret_block(key, salt, 0, n).substr(0, 32) + root + sample + bytes_of(answers.data(), answers.size());
}
