// The GPU's side of split/linear.py. It goes to functions/split/split.cu, where FlashProve's Makefile finds it.
#include "../exact/linear.cuh"

namespace exact {
namespace {

// The rule reads only the stream's codes. Target<STORE> would also write a bf16 output.
struct Rounded {
  Sums<PLAIN> in;
  Codes<2> to;
  Codes<3> raw{};
  const u16 *g = nullptr, *v = nullptr;

  void clear(Card &c) const {
    to.clear(c);
    if (g) raw.clear(c);
  }
  DEVICE void pad(u32 i, bool all) const {
    const Code<2> zero = {wordsOf<2>(0), to.site.last, {0, 0}};
    if (to.holds(i, all)) to.put(i, {zero, zero, zero, zero});
    if (g && raw.holds(i, all)) {
      const Code<3> blank = {wordsOf<3>(0), raw.site.last, {0, 0}};
      raw.put(i, {blank, blank, blank, blank});
    }
  }

  // Keep the unrounded dot for the fold. A SIGN code subtracts a boundary of zero.
  __device__ __noinline__ Code<2> stretch(u32 i, Long &sum) const {
    raw.put(i, raw.encode<SIGN>(i, sum));
    const u16 bits = g[i];
    if (!bits) return to.encode<STORE>(i, sum);  // Prefixes and checked exceptions.
    const auto factor = fromBf16(bits);
    Long moved;
    moved.add(sum);
    moved.add(sum, i32(factor.m.w[0]), factor.e);
    moved.add(factor * fromBf16(v[i]), -1);
    return to.encode<STORE>(i, moved);
  }

  __device__ __noinline__ Code<2> stretch(u32 i, Number<2> shortSum) const {
    Long sum(shortSum);
    return stretch(i, sum);
  }

  DEVICE u32 four(int row, int j, u32 i) const {
    Number<2> sums[4];
    in.prefetch(row, j);
    const u32 rare = in.load(row, j, sums);
    Code<2> codes[4] = {};
    // Sign extension gives encode its four equal high bits. Leave rare lanes for one(), without boxing them twice.
    UNROLL for (int v = 0; v < 4; v++)
      if (!(rare >> v & 1)) codes[v] = g ? stretch(i + v, sums[v]) : to.encode<STORE>(i + v, sums[v].resized<3>());
    to.put(i, codes);
    return rare;
  }

  __device__ __noinline__ void one(int row, int j, u32 i, u32) const {
    Long sum;
    in.addWhole(sum, row, j);
    to.put(i, g ? stretch(i, sum) : to.encode<STORE>(i, sum));
  }
};

// The expert's number lies as 16 high + low in two bf16 numbers. toy_linear.py and the checker write no others.
__global__ void chooseKernel(u32 *choice, const u16 *small, u32 rows, u32 pitch, u32 experts) {
  // Even a malformed public row mustn't index past the units or the peer pointers. The rule checks the ID.
  auto whole = [](u32 bits) { return bits >= 0x3f80 && bits < 0x4280 ? (128 + (bits & 127)) >> (134 - (bits >> 7)) : 0u; };
  for (u32 t = blockIdx.x * blockDim.x + threadIdx.x; t < rows; t += gridDim.x * blockDim.x)
    choice[t] = (16 * whole(small[t * pitch]) + whole(small[t * pitch + 1])) % experts;
}

}  // namespace

CALL(split_product) {
  const Json &b = j["bufs"];
  const i64 all = c.config()["experts"].num(), held = all / c.cards, tokens = c.buffer(b["choice"]).n;
  REQUIRE(held > 0 && all % c.cards == 0 && tokens > 0 && c.buffer(b["in"]).n % tokens == 0);
  const int inputs = c.buffer(b["in"]).n / tokens, outputs = c.buffer(b["weights"]).n / held / inputs;
  const u16 *x = c.at<u16>(b["in"]);
  const Weights w(c, {Matrix(c, b["weights"], inputs, outputs, true)});
  Product<PLAIN> product(c, tokens, inputs, outputs, true);
  product.routeBy(b["choice"], all, 1, 1, false);  // The other form of routeBy takes at most 256 experts.
  Rounded job{product.sums(w, 0, x, nullptr), {c, b, "", "stream"}};
  if (b.has("g")) {
    job.raw = Codes<3>(c, b, "raw", "sums");
    job.g = c.at<u16>(b["g"]);
    job.v = c.at<u16>(b["v"]);
    REQUIRE(job.raw.n == job.to.n && c.buffer(b["g"]).n == job.to.n && c.buffer(b["v"]).n == job.to.n);
  }
  REQUIRE(job.to.n == tokens * outputs && c.buffer(b["cells"]).n == 3 * job.to.n);
  return inTurn({[=] { product.route(w, x, nullptr); }, coding(c, tokens, w.parts[0], job), [&c] { c.barrier(); }});
}

CALL(split_choice) {
  const Json &b = j["bufs"];
  u32 *choice = c.at<u32>(b["choice"]);
  const u16 *small = c.at<u16>(b["small"]);
  const u32 rows = c.buffer(b["choice"]).n, pitch = c.buffer(b["small"]).n / rows;
  const u32 experts = c.config()["experts"].num();
  REQUIRE(pitch == 8 && experts && experts <= 1024);
  return [=, &c] { chooseKernel<<<ceilDiv(rows, 256), 256, 0, c.stream>>>(choice, small, rows, pitch, experts); };
}

CALL(split_copy) {
  const Json &b = j["bufs"];
  const u16 *in = c.at<u16>(b["in"]);
  u16 *out = c.at<u16>(b["out"]);
  const i64 n = c.buffer(b["out"]).n;
  REQUIRE(c.buffer(b["in"]).n == n);
  return [=, &c] { CUDA(cudaMemcpyAsync(out, in, 2 * n, cudaMemcpyDeviceToDevice, c.stream)); };
}

}  // namespace exact
