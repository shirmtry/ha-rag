# HA-RAG method and evaluation protocol

**Status** · Proposed protocol, before data collection. The formulas specify what the implementation must do. There are no fitted parameters or observed results in this document. [Default settings](../configs/default.yaml) hold the numerical hyperparameters. The [system matrix](EXPERIMENTS.md) lists controls and planned comparisons.

## 1. Research question

Can a shared predictor use properties of a question to choose both a dense retrieval weight and a reranking depth, reducing inference time while preserving retrieval recall and improving answer quality? The primary answer outcome is token F1 on Natural Questions (NQ). The efficiency comparison is against a fixed-depth reranker. The retrieval constraint is assessed separately from answer quality.

Learned weighting and variable reranking budgets have precedents [3, 4, 5]. The proposed contribution is their joint prediction under a recall constraint with separately fitted score temperatures. The experiments must establish whether coupling the decisions helps. No priority claim follows from the design.

## 2. What the system may see

For each dataset, freeze a deduplicated passage corpus $D$, query IDs, reference answers $A_q$ and judged relevant passage IDs $G_q$. All systems search the same corpus. Record source revisions, passage construction, evaluation coverage and hashes in the data manifest. Evidence annotations are for supervision and scoring only. No test answer, evidence link, supporting-fact flag, source question ID or question-specific candidate pool enters retrieval or generation. Use a shared index even when the source distributes context per question. Label the study as retrieval over a sampled corpus, with its actual size and relevance policy.

Sample the requested subsets once using seed 42. Deduplicate normalized questions before assignment, keep source IDs disjoint and persist the assignments. Partition each development set deterministically before training.

| Partition | Questions per dataset | Permitted use |
|---|---:|---|
| Fit | 300 | Feature statistics, score temperatures, static mixture, measured depth costs and predictor training |
| Select | 100 | Checkpoint choice, recall feasibility and choice of reference system |
| Calibrate | 100 | Post-hoc answer confidence temperature for a frozen system |
| Test | Per dataset | Final predictions and comparisons with all choices locked |

Fit preprocessing and predictor parameters per dataset. Keep partitions fixed across all system seeds. Development diagnostics on any partition used for fitting must be labeled as such. A test run of a baseline may precede model construction, but test scores may never set the target, prompt, model size, operating point or training schedule. Log any deviations before a new run.

An unanswerable question has an empty answer set and no positive passage. Keep it in answer scoring and confidence calibration. Exclude it from relevance-based means and report the denominator. Flag missing judgments for answerable queries separately. A judged question whose relevant documents are absent from the retrieved set **is a miss** and contributes zero to retrieval metrics. Never filter a question because a system failed to find its evidence.

## 3. Retrieval and reference systems

Let $q$ be a query and $d$ a passage with stable ID. Resolve ties by ascending passage ID, including at the candidate boundary. Use a common Unicode word tokenizer with case folding for the sparse index and query statistics. Preserve the original text for neural encoders.

### Sparse retrieval

Use `rank_bm25.BM25Okapi` [1]. For occurrence count $f_{td}$, corpus size $N$, document frequency $n_t$, mean passage length $\bar L$ and passage token count $L_d$,

$$
I_t=\log\frac{N-n_t+0.5}{n_t+0.5},\qquad
s_B(q,d)=\sum_{t\in q} I'_t\frac{f_{td}(k_1+1)}{f_{td}+k_1(1-b+bL_d/\bar L)}.
$$

Use the library defaults in the configuration. Replace negative $I_t$ by the library's epsilon times the vocabulary mean of raw IDFs. Unseen terms contribute zero. Reject a corpus with no tokens.

### Dense retrieval

Use frozen `intfloat/e5-small-v2` [2]. Prepend `query: ` and `passage: ` to the respective inputs. Pool the final hidden states using the attention mask $m$, then normalize and use exact FAISS `IndexFlatIP` search on float32 vectors.

$$
v(x)=\frac{\sum_i m_i h_i(x)}{\sum_i m_i},\qquad
e(x)=\frac{v(x)}{\lVert v(x)\rVert_2},\qquad
s_D(q,d)=e(q)^\top e(d).
$$

Fail on non-finite or zero-norm embeddings. Save the index metadata, corpus order and model revision. The single-retriever systems score only their respective stream and pass the top three passages to the same reader.

### Candidate union and reciprocal rank fusion

Each retriever returns up to $M=100$ unique passages. Let $L_r$ denote its ranked list and $C_q=L_B\cup L_D$ the union. This budget exceeds the largest reranking depth. For score-based hybrids, evaluate **both** retrievers on every member of the union. Never use a fabricated zero to stand in for a missing score. Reciprocal rank fusion (RRF) uses only the original one-based ranks [3a]. A document outside a list gets no contribution from that list.

$$
s_{\mathrm{RRF}}(q,d)=\sum_{r\in\{B,D\}:\,d\in L_r}\frac{1}{60+\operatorname{rank}_r(d)}.
$$

### Static score fusion

Use the population mean $\mu_{qr}$ and standard deviation $\sigma_{qr}$ of each retriever's scores over $C_q$. For numerical floor $\varepsilon$, define

$$
z_{qr}(d)=\frac{s_r(q,d)-\mu_{qr}}{\max(\sigma_{qr},\varepsilon)},\qquad
s_{\mathrm{static}}(q,d)=a z_{qD}(d)+(1-a)z_{qB}(d).
$$

A constant stream has zero standardized scores. Select one fixed $a$ per dataset from the configured grid on **fit** by maximizing mean Recall@10, then NDCG@10, then proximity to equal weighting, then smaller $a$. This baseline tests a convex combination [3] without temperature scaling or a learned query weight. None of the four retrieval baselines use a cross-encoder.

## 4. Calibrated fusion

For each retriever, use a softmax over the shared candidate union. Evaluate the log normalizer with log-sum-exp. Use a positive scalar $T_r$ fitted once on **fit** for each dataset and retriever [6].

$$
p_r(d\mid q,T_r)=\frac{\exp(z_{qr}(d)/T_r)}{\sum_{u\in C_q}\exp(z_{qr}(u)/T_r)}.
$$

Let $P_q=G_q\cap C_q$ and let $F_+$ contain fit queries with $|P_q|>0$. Minimize the query-averaged cross-entropy against a uniform target on the observed positives.

$$
T_r^*=\arg\min_{T\in[0.05,20]} -\frac{1}{|F_+|}\sum_{q\in F_+}\frac{1}{|P_q|}\sum_{d\in P_q}\log p_r(d\mid q,T).
$$

Optimize in log-temperature space. Report the number of usable fit queries, negative log-likelihood before and after fitting, optimizer status and boundary solutions. If $F_+$ is empty, record a failed fit. A candidate miss cannot teach a within-list distribution. It still counts in the recall constraint. A flat stream yields a uniform distribution.

The shared predictor produces a dense weight $\alpha_q$. Write $\operatorname{norm}_{r}(q,d)=p_r(d\mid q,T_r^*)$. Sort the candidates by

$$
s_{\mathrm{HA}}(q,d)=\alpha_q\operatorname{norm}_D(q,d)+(1-\alpha_q)\operatorname{norm}_B(q,d).
$$

Here, normalization depends on the question and the temperatures are shared across questions. The resulting mass is conditional on the candidate union. It is distinct from the probability that a generated answer is correct.

## 5. Query-adaptive reranking

### Inputs and shared network

Compute features using only the question. Count case-folded word tokens $n$. For token frequency $f_t$, estimate the empirical unigram entropy in nats,

$$
H(q)=-\sum_{t:f_t>0}\frac{f_t}{n}\log\frac{f_t}{n}.
$$

Set entropy to zero for an empty token sequence and reject empty input questions during preparation. Count entity spans using the frozen `dslim/distilbert-NER` tagger. Merge contiguous subwords for the same BIO span. Count a new beginning tag as a new entity. Use a fixed decision tree on the opening words as a lightweight classifier. First classify “how many” and “how much” as quantity. Then map who/whom/whose to person, where to place, when to time, why to reason, remaining how to manner, what/which to description, and everything else to other. This transparent classifier has no fitted test vocabulary. Retain its confusion risks as a limitation.

Standardize the three scalar features with means and scales from **fit**, mapping constant columns to zero. Append the one-hot question type to obtain $x_q$. A shared two-layer ReLU MLP feeds a sigmoid and a categorical head,

$$
h_q=\operatorname{ReLU}(W_2\operatorname{ReLU}(W_1x_q+b_1)+b_2),
\qquad \alpha_q=\sigma(w_a^\top h_q+b_a),
$$

$$
\pi_\theta(j\mid q)=\operatorname{softmax}(W_kh_q+b_k)_j,
\qquad k_q=\arg\max_{j\in\{5,10,20\}}\pi_\theta(j\mid q).
$$

Break depth ties toward the shorter list. Use the configured hidden widths, AdamW parameters and seeded minibatch order. The low-dimensional classifier and narrow hidden layers bound the number of learned parameters on a small development set. Compare against the constant and random policies to assess the value of learning.

### Prefix-only ranking

Let $L$ be the sorted fused list and $j'=\min(j,|L|)$. Score only the first $j'$ query–passage pairs with frozen `cross-encoder/ms-marco-MiniLM-L-6-v2`. Sort this prefix by descending raw logit, breaking ties by passage ID. Append the untouched suffix. Store the requested depth, effective depth, scores and original and final ranks. The Hub resolves the supplied model name to `cross-encoder/ms-marco-MiniLM-L6-v2` [7].

A permutation of a prefix of length $j$ cannot change Recall@$K$ when $K\geq j$. At fixed fusion, only depth 20 can change Recall@10 relative to the original order. A shorter depth can still affect the first three reader inputs, MRR and NDCG. Use this invariant to audit future experiments. Report changes caused by candidate weighting separately from changes caused by reordering.

### Constrained training

Define $R(q,j)$ as the final Recall@10 after reranking depth $j$ with the current fusion head. Define $c(q,j)$ as the measured online reranking time on the target device for that prefix after warm-up. Normalize costs by the positive mean depth-20 time on **fit**. Time actual batches at each depth. Do not infer latency by multiplying a single-pair time. The operational goal is

$$
\min_\theta \mathbb E_q[c(q,k_q)]\quad\text{subject to}\quad
\mathbb E_{q\in Q_G}[R(q,k_q)]\geq R_0,
$$

where $Q_G$ denotes questions with positive evidence judgments. On each development partition, $R_0$ is the maximum mean Recall@10 of the four retrieval baselines on that partition. A single fixed cutoff makes the comparison independent of the predicted depth. Record Recall@5 and Recall@20 as additional outcomes. The reference for answer quality is chosen separately in Section 8.

For an implementable surrogate, profile all three depths on fit questions. Frozen pair logits may be cached for training. Rebuild the prefix rankings as weights change. Refresh costs for changed prefixes or use a stored, measured cost table indexed by depth and padded input length with its approximation disclosed. Use the following losses, where the fusion loss follows the same positive-label convention as the temperature fit.

$$
\mathcal L_a=-\frac{1}{|F_+|}\sum_{q\in F_+}\frac{1}{|P_q|}\sum_{d\in P_q}\log s_{\mathrm{HA}}(q,d),
\quad \bar R_\pi=\mathbb E_{q\in Q_G}\sum_j\pi_\theta(j\mid q)R(q,j).
$$

$$
\mathcal L=\mathcal L_a+\mathbb E_q\sum_j\pi_\theta(j\mid q)c(q,j)
+\lambda(R_0-\bar R_\pi),\qquad
\lambda\leftarrow\max\{0,\lambda+\eta(R_0-\bar R_\pi)\}.
$$

Initialize $\lambda=0$. Minimize the network loss and perform dual ascent after each epoch. Treat discrete rank outcomes and measured costs as constants for gradient computation. Gradients from the fusion likelihood and the expected depth objective reach the shared trunk. This is a surrogate for discrete inference. A soft training constraint does not establish feasibility at inference.

Evaluate the actual argmax policy on **select**. Among checkpoints meeting the recall target, choose the lowest mean measured reranking latency, breaking ties by greater recall and then earlier epoch. If none qualifies, label the constraint **infeasible**, report the shortfall and retain the highest-recall checkpoint for a clearly labeled diagnostic comparison. Never lower the target after observing results. Save learned parameters, feature transforms, the temperature fits, per-epoch losses, dual variables, selection metrics and the checkpoint decision. The final table must also report end-to-end latency, including the adaptive features.

## 6. Reader and answer calibration

Send the first three final passages in rank order to the same frozen FLAN-T5 model for all systems [8]. The default reader is `google/flan-t5-base`. Use `google/flan-t5-small` only in an explicitly recorded compute profile. Keep the question and instruction intact and divide the remaining input-token budget across the passages, redistributing unused space in rank order. Store the visible passage segments so containment reflects what the reader could see. Fail a malformed empty context instead of supplying an oracle passage.

The versioned template in `generation/prompts.py` will request a short answer grounded in the supplied passages and the literal `unanswerable` for insufficient evidence [9]. Use greedy decoding with a single beam and the configured generation limit. Keep the raw text and map only a complete no-answer response to the empty answer before scoring. Report abstention behavior on SQuAD v2 separately because its labels refer to source contexts and a shared corpus can expose other evidence.

For emitted tokens $y_1,\ldots,y_m$, use a length-normalized confidence proxy. Include EOS if emitted, exclude the decoder start token and padding, and save the token log probabilities. An empty token sequence is an inference error.

$$
u_q=\exp\left(\frac{1}{m}\sum_{i=1}^{m}\log p(y_i\mid y_{<i},q,D_q)\right),\qquad
p_q(T_g)=\sigma\left(\frac{\operatorname{logit}(\operatorname{clip}(u_q,\varepsilon,1-\varepsilon))}{T_g}\right).
$$

Fit one positive $T_g$ per frozen system, dataset and seed on **calibrate** by minimizing binary cross-entropy with the exact-match indicator $e_q$ [6]. Use the same bounds as the retrieval temperatures. Fit this layer for all baselines and ablations. Report raw and calibrated ECE. Scaling affects only the confidence assigned to the answer. It cannot change the decoded tokens or the retrieved order.

## 7. Metric definitions

Recompute each metric from the immutable per-question records and frozen reference manifest. No generated text or hand-entered score may stand in for these records.

**Retrieval.** For final list $L_q$ with binary relevance $g_i=\mathbf 1[L_q[i]\in G_q]$ and one-based ranks,

$$
R@K(q)=\frac{|G_q\cap L_q[1:K]|}{|G_q|},\qquad
\mathrm{NDCG}@10(q)=\frac{\sum_{i=1}^{10}g_i/\log_2(i+1)}{\sum_{i=1}^{\min(10,|G_q|)}1/\log_2(i+1)}.
$$

The prefix includes rank $K$. Missing ranks have zero gain. Report macro recall at 5, 10 and 20. For multi-hop queries, partial evidence contributes fractional recall. Also record complete supporting-evidence coverage when annotations permit it. MRR averages the reciprocal of the first relevant rank, zero on a miss. Use the same top-100 search horizon for MRR across systems to avoid rewarding the longer hybrid union. State that truncation alongside the MRR column. Never substitute answer-string containment for passage relevance without disclosing an explicit proxy and its coverage.

**Answers.** Save all aliases and report the best exact match and best multiset token F1 separately across valid aliases. Normalize English answers by case folding, punctuation deletion, standalone article removal and whitespace collapse. Use the same normalization for predictions and aliases. For normalized predicted tokens $Y$ and gold tokens $A$,

$$
\mathrm{EM}=\mathbf 1[Y=A],\qquad F_1=\frac{2\sum_t\min(f_t(Y),f_t(A))}{|Y|+|A|}.
$$

Two empty sequences score one and a single empty sequence scores zero. Score an unanswerable reference against the empty answer. Flag an answerable reference that normalizes entirely away and use a documented literal-match fallback to avoid rewarding abstention. Answer containment is an indicator that a nonempty normalized reference occurs as a contiguous token sequence in any one of the visible passages. Average only over answerable questions and give the denominator. For yes/no and multi-hop answers, lexical presence alone cannot establish support.

**Calibration.** Divide $[0,1]$ into 15 equal-width bins $B_b$, left-inclusive and right-exclusive except for the final bin. With confidence $p_q$ and binary exact match $e_q$,

$$
\mathrm{ECE}=\sum_{b:|B_b|>0}\frac{|B_b|}{n}
\left|\frac{1}{|B_b|}\sum_{q\in B_b}e_q-\frac{1}{|B_b|}\sum_{q\in B_b}p_q\right|.
$$

Publish bin counts alongside the reliability diagram. Small bins and calibration subsets make the estimates uncertain.

**Efficiency.** Fix hardware, model profile, precision, thread counts, query order and batch size for comparisons. Warm up the models using development examples outside the timed interval. Measure individual queries with a monotonic clock from raw question to calibrated answer. Synchronize CUDA around timed regions. Include feature extraction, search, fusion, cross-encoding, tokenization, generation and calibration. Report index construction, loading and training separately. Never count a cached prediction as an online observation.

Report p50 and p95 in ms from recorded per-query durations. Log both the number of query–passage pairs scored and the number of cross-encoder forward calls, since a batch may contain several pairs. Report mean pairs per question alongside calls. Record peak CUDA allocation in decimal MB with model weights resident. Reset peak counters after warm-up and retain the raw byte values. CPU profiles record GPU usage as unavailable. Report counts of timeouts or errors and retain the failed attempts.

## 8. Statistical comparisons

Freeze the best **QA** baseline per dataset using mean token F1 across seeds on **select** among BM25, dense, RRF and static weighted retrieval. Break ties by EM, then lexicographic system ID. Record all four baseline comparisons and identify the preselected reference. Comparing efficiency to the fixed-depth ablation isolates the value of choosing depth.

For each system and dataset, compute a full metric $m_s$ separately for each seed. Report $\bar m\pm s_m$ with the sample standard deviation (denominator $S-1$) over the three configured seeds. Identical deterministic runs may have zero variance. Do not introduce randomness merely to obtain nonzero error bars.

Use paired query bootstrap [10, 11] with $B=1000$ resamples and fixed bootstrap seed 42. Check the exact same query IDs, gold labels and seed set for every pair. Within each dataset, sample $n$ question IDs with replacement. Reuse the same sampled indices across systems and seeds. Recompute the entire metric, including binning for ECE and quantiles for latency, then average across seeds. Estimate uncertainty conditional on the selected corpus, seeds and learned checkpoints. A question appearing in three runs remains a single resampling unit.

For $\widehat\Delta=\bar m_{\mathrm{HA}}-\bar m_{\mathrm{ref}}$, use the 2.5th and 97.5th percentiles of $\Delta_b^*$ for the paired 95% interval. Compute the two-sided centered-bootstrap null test with a finite-sample correction,

$$
p=\frac{1+\sum_{b=1}^{B}\mathbf 1\{|\Delta_b^*-\widehat\Delta|\ge |\widehat\Delta|\}}{B+1}.
$$

Give percentile intervals for each system as well. NQ F1 against the preselected baseline is the primary test. Mark secondary tests as exploratory and report both raw and Holm-adjusted values within each declared family. Summarize device-level memory by run, without treating a single device peak as independent query observations. Report incomplete matched comparisons instead of silently dropping a seed or a query.

## 9. What would count as evidence

- A gain in QA quality requires a positive paired F1 difference. Report the interval and test even for a loss or a tie.
- A latency claim requires measured savings against the fixed-depth control. Fewer scored pairs alone cannot establish faster inference.
- Report selection feasibility and held-out recall differences separately. A training constraint is no guarantee of held-out noninferiority.
- Compare raw and calibrated ECE on untouched questions. Include any deterioration. Inspect how frequently the predictor selects each depth, including collapse to a constant choice.
- A component claim relies on the corresponding controlled comparison in [EXPERIMENTS.md](EXPERIMENTS.md). Limited judgments, a sampled corpus, weak type classification, noisy timing and restricted calibration data constrain interpretation.

## Method sources

These identifiers support the design. Full manuscript bibliography verification is scheduled for Phase 6.

- [1] Brown, `rank-bm25` 0.2.2, `rank_bm25.py`, `BM25Okapi` implementation. Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, DOI `10.1561/1500000019`.
- [2] Wang et al., *Text Embeddings by Weakly-Supervised Contrastive Pre-training*, arXiv `2212.03533`. The `intfloat/e5-small-v2` model card specifies prefixes and pooling.
- [3] Bruch, Gai and Ingber, *An Analysis of Fusion Functions for Hybrid Retrieval*, arXiv `2210.11934`.
- [3a] Cormack, Clarke and Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR 2009, DOI `10.1145/1571941.1572114`.
- [4] Hsu, Wang and Tzeng, *DAT: Dynamic Alpha Tuning for Hybrid Retrieval in Retrieval-Augmented Generation*, arXiv `2503.23013`.
- [5] Meng et al., *Ranked List Truncation for Large Language Model-based Re-Ranking*, arXiv `2404.18185`.
- [6] Guo et al., *On Calibration of Modern Neural Networks*, PMLR 70, `guo17a`. The retriever and sequence-confidence objectives above adapt this technique to different targets.
- [7] Model cards for `cross-encoder/ms-marco-MiniLM-L6-v2` and `dslim/distilbert-NER`. Exact revisions are recorded in the configuration.
- [8] Chung et al., *Scaling Instruction-Finetuned Language Models*, arXiv `2210.11416`.
- [9] Rajpurkar, Jia and Liang, *Know What You Don’t Know: Unanswerable Questions for SQuAD*, ACL Anthology `P18-2124`.
- [10] Koehn, *Statistical Significance Tests for Machine Translation Evaluation*, ACL Anthology `W04-3250`.
- [11] Dror et al., *The Hitchhiker’s Guide to Testing Statistical Significance in Natural Language Processing*, ACL Anthology `P18-1128`.
