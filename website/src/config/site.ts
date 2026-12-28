/**
 * Central configuration and verified proof-bundle facts for the NemoFlash site.
 *
 * Every numerical figure, SHA-256 digest, and caveat here is sourced verbatim from:
 *   - nemoflash-ultra-proofs/claims.json, START-HERE.md, manifest.json, overhead/report-output.txt
 *   - docs/SPEC.md, rfcs/0018-reversible-ultra-ingest.md, rfcs/0019-ultra-weight-files.md
 *   - Verified competitive landscape & archive split dossier (2026-12-28)
 */

export const SITE_CONFIG = {
  name: 'NemoFlash',
  org: 'Lucid Computing',
  tagline:
    'Full end-to-end cryptographic proofs of native BF16 inference for NVIDIA Nemotron 3 Ultra 550B-A55B',
  repoOwner: 'Lucid-Computing',
  repoName: 'NemoFlash',
  repoUrl: 'https://github.com/Lucid-Computing/NemoFlash',
  upstreamRepoUrl: 'https://github.com/anthropics/FlashProve',
  prUrl: 'https://github.com/Lucid-Computing/NemoFlash/pull/69',
  discussionsUrl: 'https://github.com/Lucid-Computing/NemoFlash/discussions/71',
  discussionsNumber: 71,
  hfModelUrl:
    'https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498',
  pins: {
    upstreamVersion: 'v0.20.0',
    upstreamCommit: 'c0b901329435f3060a9b98720529ef1d5575ae69',
    upstreamShort: 'c0b9013',
    nemoflashPr: 69,
    nemoflashCommit: '05bde2ffbbd68afd907f733c6804bbf1f74e4cbc',
    nemoflashShort: '05bde2f',
    forkCommit: '23533063368f5e9a627ba44c50f2dce65a63660d',
    forkShort: '2353306',
    forkTree: '2c5cfee58cfa3f1f63b626e98c81454be6913895',
    modelId: 'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16',
    modelRevision: '77df655d5e9f8362164ed14dd8b48f8bce657498',
    modelShort: '77df655',
    sourceManifestSha256: 'ce700824401beb1733ee31ede75fa9f5e2000b2ce69e85d2d660150e8f313ba8',
    derivedManifestSha256: 'd3fd831462e3a7793849c95f6899529c524ad2626f4b85b2ef8ce871aacb2847',
    parSha256: 'dce2de178bc575cc409f7b1096bf8df9f880b708a1944e137b75835d5c437943',
    leanSuiteSum: '61ae5ca64e7ddeeadf3be25d660e4a47f4ea0e82be4c76c5981aaa3215879a55',
  },
  leanStats: {
    version: '4.33.1',
    files: 3_428,
    theorems: 121_409,
    sorries: 0,
    axioms: ['propext', 'Classical.choice', 'Quot.sound'],
    wallMinutes: '64–65 min (verified twice on two Linux x86-64 machines)',
  },
} as const;

export const ARCHIVE_PARTS = {
  tarballName: 'nemoflash-ultra-proofs.tar.gz',
  tarballBytes: 71_854_631,
  tarballDisplay: '71.85 MB (68.53 MiB)',
  tarballSha256: '769117d8a2658e1e6563e2c47fc76fcbe40d3593a34c481358e71929ede7cdd3',
  checksummedFiles: 130,
  parts: [
    {
      name: 'nemoflash-ultra-proofs.tar.gz.part01.zip',
      bytes: '20,000,170 B (19.07 MiB)',
      sha256: '975cd057ed69c500345912bcad5379e2f80bdbc3bbf373c3e149771955480609',
    },
    {
      name: 'nemoflash-ultra-proofs.tar.gz.part02.zip',
      bytes: '20,000,170 B (19.07 MiB)',
      sha256: '09d0b98972389ba19821ef737c691e2160682d82f4336ce982dcbd0849239511',
    },
    {
      name: 'nemoflash-ultra-proofs.tar.gz.part03.zip',
      bytes: '20,000,170 B (19.07 MiB)',
      sha256: '99d26f028c55c308d9967530205b1775fa3602a22e1c2ee0da2515c39b4e7c96',
    },
    {
      name: 'nemoflash-ultra-proofs.tar.gz.part04.zip',
      bytes: '11,854,801 B (11.31 MiB)',
      sha256: 'b7555df47122e7182d28bd4466f4e6194459c3959dd6e401f344b00675d8dc13',
    },
  ],
} as const;

export const PROOFS = {
  verifierKey: 'fbb40e6601aabf4db359ba7319a045fbaac1dc74d1803af62bae97559cbd2409',
  specDigest: '2d20c031c3f822821e561ff1cd8a62a1f555a3eef9d2731bd62fb6af86442da4',
  textDigest: '24315125453b63788c8ff12abc23d13b3fbd21b6f0dd3f5b72b5fcd821e09cf9',
  oneReply: {
    id: 'one-reply',
    date: '2026-12-24',
    title: 'Single-reply proof (secret PRF commitment key)',
    prompt: 'What is 2 + 2? Reply with just the digit.',
    reply: '4',
    requests: 1,
    slots: 8,
    tokensIn: 30,
    tokensOut: 1,
    scoreG: 0,
    proofBytes: 18_435_474,
    totalBundleBytes: 27_300_323,
    weightsCommitProofBytes: 8_226_626,
    safeguardProofBytes: 634_474,
    receiptsBytes: 1_373,
    proofSha256: '00a9437ce99aafa991c2f6a3e2a63fa5b97ff7ff4cb37d735e28ceadb8c7243b',
    bundleSumsSha256: '66e713514920ac186d01e22fe9e5dcbef76a13247ae34b3a5983a9351ca251bc',
    modelCommitment: '2c410b667e88b45195588ccba06f43155ea713484acfd74901073ab13fe7ff7f',
    safeguardsCommitment: 'd6a813ca7cbf2819ed62acd2c9b6202368fcdcea641397879982de93e21c2af6',
    proveSeconds: 200.673,
    verifySeconds: 25.648,
    writeSeconds: 118.569,
    controlSeconds: 120.632,
    setupSeconds: 13_820.782,
    hidingMode: 'Zero-knowledge proof — secret random PRF key (hides weights; 27 patches)',
    verifiedMachines:
      'Cross-host internal replay: Machine-B (64 CPU threads, Lean + proved verifier without fast/) and Machine-C (from-scratch Lean VK, with fast/)',
  },
  eightReplies: {
    id: 'eight-replies',
    date: '2026-12-27',
    title: 'Eight-reply batch proof (published commitment key)',
    prompt: 'Eight multilingual prompts of 989–991 tokens (7,923 input tokens total)',
    reply: '"omp", "no", " a", "ork", " explain", " the", " ", "ください"',
    requests: 8,
    slots: 8,
    tokensIn: 7_923,
    tokensOut: 8,
    scoreG: 0,
    proofBytes: 18_433_394,
    totalBundleBytes: 27_358_336,
    weightsCommitProofBytes: 8_226_402,
    safeguardProofBytes: 635_978,
    receiptsBytes: 60_186,
    proofSha256: '49915a808d76629d2a17d4f66e4b5e569ce88ce46bc020f0bee4cc1167ca783d',
    bundleSumsSha256: '36ebce0e8cc8ebcecf983b9883b3dc7746d6b1642373f9697c3035503efeb2c5',
    modelCommitment: '49179085a94e097b3df0190eb04613770d2c122b2c2561690ede80a385595b5a',
    safeguardsCommitment: '4e38a7ae7b9aa01aef9dfd28d1897ba66128be02389044f6caaae10d351c7dc6',
    proveSeconds: 192,
    verifySeconds: 25,
    hidingMode: 'Public-weight validity proof (--published via verify/published.patch; weights not hidden)',
    verifiedMachines:
      'Cross-host internal replay: Machine-A (prover host, without fast/) and Machine-C (from-scratch Lean VK, with fast/)',
  },
} as const;

export const OVERHEAD = {
  vllmVersion: '0.35.0',
  vllmTokPerSec: 17_725,
  vllmTokPerSecZeroTrafficEst: 21_314,
  batch112: {
    requests: 112,
    tokensPerBatch: 112_112,
    positionsPerBatch: 114_688,
    meanBatchSeconds: 207.2,
    minBatchSeconds: 206.6,
    maxBatchSeconds: 207.8,
    tokensPerSecond: 541,
    tokensPerSecondPerCard: 68,
    factorVsVllm: 32.8,
    factorVsZeroTrafficEst: 39,
    proofBytesApprox: 28_700_000,
    batchTimesSec: [
      206.84, 207.53, 206.65, 207.70, 207.36, 207.02, 206.95, 206.67, 207.76, 206.78, 207.48, 207.32, 206.80,
    ],
  },
  batch8: {
    requests: 8,
    tokensPerBatch: 8_008,
    positionsPerBatch: 8_192,
    meanBatchSeconds: 22.1,
    minBatchSeconds: 21.9,
    maxBatchSeconds: 22.3,
    tokensPerSecond: 363,
    tokensPerSecondPerCard: 45,
    factorVsVllm: 48.9,
    factorVsZeroTrafficEst: 59,
    proofBytesApprox: 18_433_000,
    batchTimesSec: [
      22.04, 21.88, 21.85, 21.99, 22.17, 22.08, 22.23, 22.31, 22.23, 22.20, 22.22, 21.99, 21.94,
    ],
  },
} as const;

export const RESCALING = {
  totalNeuronsRescaled: 336_168,
  percentOfRoutedExperts: 0.27,
  totalBf16WordsChanged: 1_376_944_128,
  rewrittenShards: 15,
  unchangedShards: 217,
  totalShards: 232,
  rewrittenBytes: 74_790_087_896,
  pytorchPromptsTested: 4_097,
  pytorchLogitsCompared: 537_001_984,
  pytorchLogitDiffs: 0,
  flashproveRefLogitsCompared: 131_072,
  flashproveRefLogitDiffs: 0,
  blocks: [
    {
      block: 1,
      frameLayer: 0,
      originalExp: -7,
      targetExp: -23,
      lowestClampSafeExp: -10,
      faintTotal: '1.236 × 10⁻¹⁶',
      faintLimit: '1.920 × 10⁻²⁷',
      overflowOrders: 10.81,
      neurons: 7_570,
    },
    {
      block: 3,
      frameLayer: 1,
      originalExp: -4,
      targetExp: -20,
      lowestClampSafeExp: -7,
      faintTotal: '5.603 × 10⁻¹⁴',
      faintLimit: '1.169 × 10⁻²⁴',
      overflowOrders: 10.68,
      neurons: 72_094,
    },
    {
      block: 5,
      frameLayer: 2,
      originalExp: -3,
      targetExp: -11,
      lowestClampSafeExp: -6,
      faintTotal: '1.564 × 10⁻¹²',
      faintLimit: '5.259 × 10⁻¹⁵',
      overflowOrders: 2.47,
      neurons: 256_504,
    },
  ],
} as const;

export const ZKML_LANDSCAPE = [
  {
    system: 'NemoFlash (Lucid Computing)',
    url: null,
    model: 'NVIDIA Nemotron 3 Ultra (native BF16; Mamba-2 + NoPE Attn + LatentMoE)',
    params: '549.3B backbone (560.5B stored) / 55.0B active',
    precision: 'Native BF16 (0.27% reversible rescaling)',
    scope: 'Full end-to-end (all 60 FP layers; 1K ctx, limit = 1 published)',
    publicArtifact: 'Yes (open-source; 2 verified 8-slot proofs in Discussion #71; 27+1 patches)',
    speed: 'Unverified 112-slot timing: 541 tok/s on 8×H200 (68/GPU; prover self-check only)',
    proofAndVerify: 'Published 8-slot: 18.4 MB, ~25 s CPU w/ Lean · 112-slot timing: 28.7 MB (unverified)',
    highlight: true,
  },
  {
    system: 'Anthropic FlashProve v0.20.0',
    url: 'https://www.anthropic.com/research/progress-on-flashprove',
    model: 'Llama 4 Maverick & Nemotron 3 Super (10/12-bit int & BF16 PoC)',
    params: '400B / 17B (Maverick); 120.7B / 12.2B (Super)',
    precision: '10/12-bit int & BF16 PoC',
    scope: 'Full end-to-end (1K–256K ctx)',
    publicArtifact: 'Yes (Apache-2.0, listed keys)',
    speed: '852 tok/s/H100 (BF16); 3,680 tok/s/H100 (10-bit)',
    proofAndVerify: '23–24 MB (1K); 0.3–0.6 s 1-core CPU',
    highlight: false,
  },
  {
    system: 'VerInf (Kapelko, Neuwirth, Petrie)',
    url: 'https://github.com/JamesPetrie/VerInf',
    model: 'Llama 4 Maverick (integer, Ligero)',
    params: '400B / 17B',
    precision: 'Integer (Ligero)',
    scope: 'Full end-to-end (1,000-tok pass)',
    publicArtifact: 'Yes (open-source repo)',
    speed: '~0.02 tok/s (14.3 h on 1× DGX Spark)',
    proofAndVerify: '93.6 GB proof; ~1 day verify',
    highlight: false,
  },
  {
    system: 'Attestable (commercial, Dec 4, 2026)',
    url: 'https://attestable.com/blog/provable-security-survive',
    model: 'Modified GLM-5.3 (int-quantized, 78 layers); Llama 4 Maverick (int)',
    params: '754B-class / ~40B active (GLM-5.3); 400B / 17B (Maverick)',
    precision: 'Integer-quantized (120-bit PQ ZK)',
    scope: 'Full end-to-end (claimed; ≤1M ctx GLM-5.3, 1K Maverick)',
    publicArtifact: 'No (closed-source; no public code, verifier, or proof artifacts)',
    speed: '8×H200: GLM-5.3 110–150 tok/s/GPU @ 128K, 40–42 @ 1M; Maverick ~1,200/GPU @ 1K',
    proofAndVerify: '~3.5 MB, ~200 ms CPU (GLM-5.3); 2.77 MB, 40 ms (Maverick)',
    highlight: false,
  },
  {
    system: 'FlashProve-Next (arXiv:2611.33741)',
    url: 'https://arxiv.org/abs/2611.33741',
    model: 'Qwen3-30B-A3B-FP8 / Qwen3-4B (BF16 / FP8 / MXFP4)',
    params: '30B / 3B (largest)',
    precision: 'BF16 / FP8 / MXFP4',
    scope: 'Partial (spot-checked sampled circuit)',
    publicArtifact: 'Yes (Qwen3-4B proof)',
    speed: '50–114 s prove stage (1× GPU)',
    proofAndVerify: '8.39 MB; 283–391 ms Rust',
    highlight: false,
  },
  {
    system: 'ZK-DeepSeek (arXiv:2511.19902)',
    url: 'https://arxiv.org/abs/2511.19902',
    model: 'DeepSeek-V3 submodules (Int64/Int32, o1js Kimchi)',
    params: '671B target (not proved end-to-end)',
    precision: 'Int64/Int32 (o1js Kimchi)',
    scope: 'Component-only (8 isolated ops; no full 61-layer proof)',
    publicArtifact: 'Submodule code only',
    speed: '56.7 h CPU for one 24×7168×512 GeMM',
    proofAndVerify: '32–36 KB per isolated component',
    highlight: false,
  },
] as const;

export const EXPLICIT_LIMITS = [
  {
    title: 'Commitment binding vs. model identity',
    detail:
      'The verifier checks a cryptographic commitment, not a model name. That rescaled Nemotron 3 Ultra lies behind the commitment rests on Lucid Computing’s conversion and setup records. Proof 1 (one-reply) is a weight-hiding ZK proof (secret PRF key); Proof 2 (eight-replies) is a public-weight validity proof (--published via verify/published.patch).',
  },
  {
    title: 'Reversible weight rescaling (0.27%) & floor/clamp semantics',
    detail:
      '336,168 routed expert neuron pairs in blocks 1, 3, and 5 were power-of-two rescaled so FlashProve’s stock converter accepts them. Stored-weight shard inversion is bit-for-bit exact to NVIDIA’s SHA-256 on all 15 shards, and unclamped PyTorch BF16 logits matched on 4,097 synthetic prompts (537M logits, 0 diffs). FlashProve’s non-homogeneous floor/clamp operator Φ was spot-checked on one prompt; full RFC 0008 corpus calibration remains pending.',
  },
  {
    title: 'Unlisted verifier key & unaudited fork',
    detail:
      'The Ultra verifier key (fbb40e66…) is unlisted, so Anthropic’s Rust-verifier theorem is not claimed for it. Six patches touch .lean files (widening Scan.ok, MixScanTop.wide, Dsl.sized, Experts.ok, and non-theorem cards guards; zero top-level soundness theorems changed in FinalTop/BareCompiled). readable/ is not yet adapted, proved/check.sh stops at upstream ../SUMS, and nobody outside Lucid has audited the fork or re-checked the proofs.',
  },
  {
    title: 'Quick check vs. full Lean verification',
    detail:
      'The 3-minute Docker --quick path runs on Anthropic’s unchanged FlashProve binaries (tested on arm64 Mac), checking only generic IOP transcript consistency against the prover-supplied key without Lean or verifying Ultra’s B1–B5 invariants. Full checking derives the key from scratch (~2 h on 96 CPU threads, 45.98 GiB / 49.37 GB peak RSS).',
  },
  {
    title: 'FlashProve arithmetic, single-token scope & stand-in safeguard',
    detail:
      'Both published proofs are single-token greedy (limit = 1, temp = 0, 1K ctx). Exact (G = 0) certifies exact first choice under FlashProve’s BF16 exact-sums function ("state space drops old tokens, and floors and clamps go untold"), not necessarily NVIDIA/vLLM rounding. The safeguard model is FlashProve’s stand-in placeholder.',
  },
  {
    title: 'Steady-state overhead scope & benchmark comparability',
    detail:
      'The 32.8× and 48.9× overhead figures come from separate unverified synthetic-token timed runs (timing logs archived in overhead/; 30 proof binaries excluded, checked only by prover self-check — no 112-req proof was client-verified) against eager BF16 vLLM 0.35.0 with NVLS off (~39× / ~59× traffic-free estimate). Not comparable to Anthropic’s 12–22× FP8-expert H100 range.',
  },
] as const;
