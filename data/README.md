# The labeled data

`mt_bench_human_160.jsonl` is 160 answer pairs where human experts picked the better answer.

**Source:** [`lmsys/mt_bench_human_judgments`](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments), released with Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" ([arXiv 2306.05685](https://arxiv.org/abs/2306.05685)). The votes come from expert labelers, mostly graduate students with expertise in each question's topic, comparing answers from six models (GPT-4, GPT-3.5, Claude-v1, Vicuna-13B, Alpaca-13B, LLaMA-13B) to the 80 MT-Bench questions.

**License:** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), same as the source. This file is a subset with changes (below).

**Changes from the source** (`scripts/build_dataset.py` rebuilds it):

- first-turn votes only
- votes grouped by question and model pair; tie votes dropped; pairs kept only when one model won a strict majority of the rest
- 20 pairs sampled per MT-Bench category (writing, roleplay, reasoning, math, coding, extraction, stem, humanities), seed 7
- answer A and B are in the order the first voter on that pair saw them; the humans picked A in 81 of 160
- `gpt4_2023_verdict` is GPT-4's own verdict on the pair from the same release (`gpt4_pair` split); "tie (inconsistent)" means GPT-4 changed its pick when the answers were swapped

Fields: `id`, `question_id`, `category`, `question`, `model_a`, `model_b`, `answer_a`, `answer_b`, `human_winner` (`A` or `B`), `human_votes`, `human_nontie_votes`, `human_majority_votes`, `human_vote_winners`, `gpt4_2023_verdict`.

Three answers are empty: LLaMA-13B returned nothing on one coding question, and the humans picked the other answer each time.

## Use your own labels instead

Any JSONL with `id` (text, different for each pair), `question`, `answer_a`, `answer_b` and `human_winner` (`A` or `B`) works with `check_judge.py --data your_file.jsonl`. Add `category` to get agreement by category. Start with 100 to 200 pairs your own reviewers labeled. With the 160 pairs here, each judge's 95% interval was 11 to 14 points wide, so small gaps between judges may not be real.
