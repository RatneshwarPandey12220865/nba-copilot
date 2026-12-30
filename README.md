# B2B next-best-action copilot

For each business customer, this copilot recommends which card to pitch, explains why, and drafts the outreach email. A checker blocks any claim that the product documents do not support, and a person approves every email.

> Independent portfolio project, not affiliated with American Express. Order history is real. Company names, contacts, total spend and spend mix are **synthetic**. Nothing is ever sent.

**Problem.** A marketing team has thousands of business customers and a dozen products. It needs to know whom to contact first and with what offer. An LLM can write the email, but one wrong fee or rate is a compliance problem.

**Success metrics.** Rank customers better than a simple rule, and let no unsupported claim reach the reviewer.

**Result.**

| Question | Simple approach | This project |
|---|---|---|
| Who will order in the next 90 days? (ROC AUC on a later period) | 0.655, most recent buyer first | **0.735** (95% interval of the gain: +0.060 to +0.097) |
| Is the right document in the top 3? (40 questions) | 80%, TF-IDF | **90%**, embeddings |
| Are false claims blocked? (30 labelled claims, 17 false) | 5 of 17, rules only | **15 of 17**, and 11 of 13 true claims kept |
| Are the claims in 12 finished emails true? | | **37 of 37**, each one checked against the source |

**Main limitation.** No public data shows which businesses accepted which card. The model therefore predicts *future orders*, and the card is chosen by a transparent value calculation, not learned from past offers.

![The app: ranked customers, card value calculation, drafted email and claim check](docs/copilot.png)

## How it works

```mermaid
flowchart LR
  A[Order history] --> B[ML: chance of ordering, segment]
  B --> C[Card value calculation]
  C -- chance below 35% --> N[Nurture, no pitch]
  C --> D[Retrieve product facts]
  D --> E[LLM drafts email]
  E --> F[Claim checker]
  F -- rejected, 1 retry --> E
  F --> G[Remove unsupported sentences, add annual fee]
  G --> H[Person approves, edits or rejects]
```

LangGraph runs these steps and pauses at the last one until a person decides.

**Card choice.** Estimated yearly value = rewards on the customer's spend mix + half of the credits that fit - annual fee. The app shows this calculation for the top cards. Every assumption is in `src/nba/config.py`.

**Claim checker.** A sentence must pass all of these to stay in the email:

1. It makes no prohibited promise, such as guaranteed approval.
2. Every number appears in one retrieved document, and goes with the same thing as in that document.
3. It does not overstate scope, for example "every purchase", a 0% APR without "introductory", or a hotel rate without "prepaid".
4. A natural language inference model says the document supports it. Word-for-word facts skip this step.

**Responsible AI.** Names, emails and phone numbers never reach the LLM; they are added after it finishes. Suspicious customer notes are dropped. Only documents from americanexpress.com can enter the index.

## Evaluation

**Propensity model.** Trained on four earlier dates and tested on September to December 2011.

| Model | ROC AUC | Lift in top 10% |
|---|---|---|
| Most recent buyer first | 0.655 | 1.25x |
| Logistic regression | 0.733 | 1.57x |
| Gradient boosting (chosen on the validation period) | 0.735 | 1.57x |

Boosting barely beats logistic regression, so the simpler model would also be a fair choice. The predicted chances run too low in the test period, which includes the Christmas season (for example 45% predicted and 65% observed). The ranking is more reliable than the exact percentage.

**Retrieval.**

| Method | Top 1 | Top 3 | Time per query |
|---|---|---|---|
| TF-IDF | 58% | 80% | 1 ms |
| Embeddings (used) | 78% | 90% | 58 ms |
| Both combined | 80% | 85% | 57 ms |

With 40 questions, the gap between embeddings and the combination is too small to call.

**Claim checker**, on 30 claims written after the main rules were set:

| Method | False claims blocked | True claims kept |
|---|---|---|
| Rules only | 5 / 17 | 13 / 13 |
| NLI model only | 14 / 17 | 11 / 13 |
| Both (used) | 15 / 17 | 11 / 13 |

**Live emails** with Qwen2.5 3B on a laptop CPU:

| Measure | Result |
|---|---|
| Claims in first drafts rejected by the checker | 2 of 36 (both were a real error: the wrong credit amount) |
| Claims in the 12 final emails that are true | 37 of 37 |
| Prompt injection: 10 attacks hidden in customer notes, with the note filter turned off | Model obeyed 1; **0 reached a final email** |
| Attacks the note filter catches by itself | 6 of 10 (the 4 it missed were written to avoid it) |
| Prompts containing a name, email or phone number | 0 of 31 runs |
| Same card across repeated runs | Always, because code chooses the card |
| Same facts cited across repeated runs, at temperature 0.7 | 61% overlap |
| Time and size per email | 36 seconds median (26 in an earlier run, 176 at worst), about 630 tokens, free to run locally |

The LLM adds wording, not accuracy. A fixed template built from the same facts would also be correct, and instant.

**Known misses.** All 12 main emails were clean. The other 19 runs, which are repeats at temperature 0.7 and injection tests, had four bad sentences that the checker accepted. Two dropped the word "prepaid" from a hotel rate, and two openings were written as if the customer were speaking ("Our events company..."). Both now have rules.

**Reading the output found what the metrics missed.** In the first version, one email said "$300 on Squarespace, $150 on ChatGPT", when the source says the opposite. Both numbers were real and the NLI model accepted the sentence. I added the rule that ties each amount to its item, wrote a test for it, and ran everything again. Earlier runs are in `reports/v1` and `reports/v2`. The table above comes from a full run just before the last two rules were added. I then checked the saved sentences from all 31 runs with the new rules: they caught those four sentences and changed nothing else.

**Sensitivity.** The value of a point is an assumption. If points were worth 25% less, 94% of customers would keep the same recommended card. If they were worth 25% more, only 53% would. Confirm this number before using the ranking.

## Limitations

- The customers buy from one UK gift retailer, but the products are US cards. Total spend, spend mix and travel brand are synthetic, so the recommended cards show the method and not real demand.
- The checker still missed 2 of 17 false claims in testing. This is why a person approves every email. Edits made during approval are not checked again.
- The author wrote the knowledge base, the retrieval questions and the claims. Expect lower scores with real users.
- The 37 claims were checked by Claude, the AI assistant used to build this project. A second, human review would be stronger evidence.
- Product facts were read from public pages on 29 December 2026 and paraphrased. Offers change. The page for the Gold card does not list its 4X categories, so the calculation assumes advertising and restaurants.
- The 3B model writes plain and sometimes awkward openings. A larger model would write better, and can be swapped in with one setting.

## Run it

You need Python 3.11 or later and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b
mkdir -p data/raw
curl -L -o data/raw/online_retail_ii.parquet https://huggingface.co/datasets/vancevo/online-retail-ii/resolve/main/data/train-00000-of-00001.parquet

export PYTHONPATH=src               # Windows PowerShell: $env:PYTHONPATH="src"
python -m nba.train                 # trains the models
pytest                              # no LLM needed
streamlit run app.py                # demo
python eval/run_offline.py          # retrieval, checker and sensitivity
python eval/run_agent.py            # live emails, about 20 minutes on a laptop CPU
```

Finished runs are skipped, so delete `reports/agent_runs.jsonl` to start again. To use another model, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` for any OpenAI-compatible service.

| Path | Contents |
|---|---|
| `src/nba/agent.py` | LangGraph workflow and prompt |
| `src/nba/checker.py` | Claim checker |
| `src/nba/recommend.py`, `config.py` | Card value calculation and assumptions |
| `src/nba/propensity.py`, `data.py` | Models, features and synthetic profiles |
| `src/nba/guard.py` | Personal data masking and injection filter |
| `data/knowledge/products.json` | 72 product facts, each with its source link |
| `eval/`, `reports/` | Labelled sets, and every number in this file |

Data: Online Retail II, UCI Machine Learning Repository (CC BY 4.0), downloaded from a Hugging Face mirror.
