# Neural Network Language Model for FC Barcelona

*A feed-forward NNLM implemented from scratch in NumPy (embeddings, hidden layer, vanilla softmax, manual back-propagation, mini-batch SGD).*

## 1. Introduction

A language model assigns a probability to the next word given the previous words. A **neural network language model** (Bengio et al., 2003) maps each word to a learned dense vector (embedding), concatenates the embeddings of the previous N words, passes them through a hidden layer and uses a softmax to give a probability to every word of the vocabulary. Similar words get similar embeddings, so the model generalises to contexts it never saw exactly. FC Barcelona is a good domain: club writing is formulaic (match reports, previews, injury and training updates, contract news), full of named entities, and its history (Cruyff, Ronaldinho, Messi, Xavi, Iniesta...) lets the same model handle both current and historical phrases.

## 2. Objective

Build, train and evaluate an NNLM completely from scratch with NumPy (no deep-learning framework, no pretrained model or embeddings) on a corpus of about 20,000 words of FC Barcelona text, so that it can predict the next word and generate short Barca-style text. The corpus must be recent (2025-2026 news) and include the history of 15 named players.

## 3. Dataset collection method

* **Recent news (primary):** the FC Barcelona official English news pages (first-team and club news). A polite crawler checks `robots.txt`, pauses between requests, follows related-article links, keeps only articles dated 2025 or later and stores only article paragraphs.
* **Player and club history (primary):** the official profile cards linked from the *Legendary Players* page (and Pedri's first-team page) plus five official club-history cards.
* **Supplement:** Wikipedia paragraphs that mention Barcelona (API, CC BY-SA 4.0), only where the official cards were too short to reach the history budget; labelled `reference`.
* **Not used:** structured statistics datasets and the generated Hugging Face dataset `tareq052/football-corpus-v3`.
* The text is used for an educational assignment only; every URL, date, title and word count is logged in `data/source_log.csv`.

## 4. Corpus statistics

| Statistic | Value |
|---|---|
| Articles in the corpus | 44 |
| **Exact final word count (cleaned)** | **16,404** |
| Raw words of the selected articles | 16,666 |
| Recent news words | 8,338 (50.8%) |
| History words | 8,066 (49.2%) |
| Words by source type | official: 14,802, reference: 1,602 |
| News date range | 2026-06-30 to 2026-11-23 |
| Unique words before filtering | 3,071 |
| Final vocabulary size | 1,424 (threshold >= 2, incl. 4 special tokens) |
| <UNK> tokens | 1,654 (9.1%) |
| Duplicates removed | 0 articles, 1 sentences |

**Player coverage check**

| Player | History blocks | History words | Mentions in corpus | Adequately covered | Main source URLs |
|---|---|---|---|---|---|
| Lionel Messi | 0 | 0 | 7 | No |  |
| Luis Suarez | 0 | 0 | 5 | No |  |
| Neymar | 0 | 0 | 1 | No |  |
| Andres Iniesta | 1 | 462 | 16 | Yes | https://en.wikipedia.org/wiki/Andrés_Iniesta |
| Sergio Busquets | 0 | 0 | 4 | No |  |
| Xavi Hernandez | 0 | 0 | 16 | No |  |
| Carles Puyol | 1 | 511 | 11 | Yes | https://en.wikipedia.org/wiki/Carles_Puyol |
| Jordi Alba | 2 | 316 | 3 | Limited | https://www.fcbarcelona.com/en/card/3802481/jordi-alba; https://en.wikipedia.org/wiki/Jordi_Alba |
| Gerard Pique | 2 | 432 | 6 | Yes | https://www.fcbarcelona.com/en/card/2909976/gerard-pique; https://en.wikipedia.org/wiki/Gerard_Piqué |
| Pedri | 1 | 461 | 19 | Yes | https://www.fcbarcelona.com/en/football/first-team/players/70486/pedro-gonzalez |
| Johan Cruyff | 1 | 353 | 19 | Yes | https://www.fcbarcelona.com/en/card/648131/johan-cruyff |
| Diego Maradona | 2 | 529 | 10 | Yes | https://www.fcbarcelona.com/en/card/648088/diego-armando-maradona; https://en.wikipedia.org/wiki/Diego_Maradona |
| Patrick Kluivert | 1 | 162 | 1 | Limited | https://www.fcbarcelona.com/en/card/648043/patrick-stephan-kluivert |
| David Villa | 2 | 368 | 2 | Limited | https://www.fcbarcelona.com/en/card/3925512/david-villa; https://en.wikipedia.org/wiki/David_Villa |
| Ronaldinho | 1 | 233 | 2 | Limited | https://www.fcbarcelona.com/en/card/648040/ronaldo-de-assis-moreira-ronaldinho |

*Limitation:* Lionel Messi, Luis Suarez, Neymar, Sergio Busquets, Xavi Hernandez, Jordi Alba, Patrick Kluivert, David Villa, Ronaldinho have limited history text in the available official pages; the best available biography was used.

## 5. Preprocessing steps

HTML tags, URLs, e-mail addresses, menus, cookie/ticket text, captions and short fragments were removed; quotes and dashes normalised; text lower-cased and **accents removed** (`Barca`, `Suarez`, `Pique`); only `. , :` and word-internal apostrophes/hyphens kept (`? ! ;` end sentences); duplicate sentences and articles removed. Tokenisation uses a hand-written regular expression. Sentences are shuffled (seed 42) and split 80/10/10 into train/validation/test.

## 6. Vocabulary creation

Words occurring at least 2 times in the cleaned corpus receive an id (most frequent first); all others map to `<UNK>`. Special tokens: `<PAD>`=0, `<UNK>`=1, `<BOS>`=2, `<EOS>`=3. Every sentence is padded with N `<BOS>` tokens on the left and one `<EOS>` on the right, and a context window of the previous N tokens predicts the next token. Vocabulary size: **1,424**; samples (context N=3): train 15,022, validation 1,989, test 1,919.

## 7. NNLM architecture

```
 w(t-N) ... w(t-1)  ->  embedding table C (V x d)  ->  concatenate (N*d)
   -> h = tanh(Wh x + bh)  (H units)  ->  z = Wo h + bo  (V logits)  ->  p = softmax(z)  ->  loss = -log p[target]
```

Selected model: N=3, d=50, H=64, activation tanh, V=1,424, **173,424 parameters** (`V*d + N*d*H + H + H*V + V`).

## 8. Mathematical explanation

```
x  = [C[w(t-N)] ; ... ; C[w(t-1)]]
h  = tanh(Wh x + bh)
z  = Wo h + bo
p_i = exp(z_i) / sum_j exp(z_j)
L  = -(1/B) sum_b log p_b[y_b]          perplexity = exp(L)

dz = (p - onehot(y)) / B
dWo = h^T dz,  dbo = sum(dz)
dh = dz Wo^T,  da = dh * (1 - h^2)
dWh = x^T da,  dbh = sum(da)
dx = da Wh^T  -> scatter-add into the embedding rows of the context words
```
The gradients were verified against finite differences (maximum relative error below 1e-4).

## 9. Training procedure

Mini-batch gradient descent (batch 32, SGD with momentum 0.9), training windows shuffled every epoch, gradient clipping at global norm 5.0, Xavier initialisation (embeddings N(0, 0.1^2)), early stopping on validation loss (patience 10, not before epoch 30), best-epoch weights restored, fixed seed 42. The model is selected by **validation perplexity**; the test set is used only once for the final numbers.

## 10. Hyper-parameter experiments

| Experiment | Context | Embedding | Hidden | LR | Epochs (max) | Best epoch | Val ppl | Test ppl | Train loss | Val loss | Time (s) | Params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 3 | 50 | 64 | 0.01 | 30 | 30 | 123.68 | 114.76 | 4.416 | 4.818 | 38 | 173424 |
| Larger context | 5 | 50 | 64 | 0.01 | 30 | 30 | 124.61 | 116.4 | 4.361 | 4.825 | 41 | 179824 |
| Larger embeddings | 3 | 100 | 64 | 0.01 | 30 | 30 | 121.32 | 115.11 | 4.336 | 4.798 | 42 | 254224 |
| Larger hidden layer | 3 | 50 | 128 | 0.01 | 30 | 30 | 118.11 | 111.1 | 4.215 | 4.772 | 49 | 274224 |
| Lower learning rate | 3 | 50 | 64 | 0.005 | 50 | 50 | 129.5 | 119.69 | 4.543 | 4.864 | 61 | 173424 |
| Higher learning rate | 3 | 50 | 64 | 0.05 | 30 | 11 | 112.38 | 101.88 | 3.878 | 4.722 | 34 | 173424 |
| Best configuration (Best-so-far with batch 32) | 3 | 50 | 64 | 0.05 | 30 | 6 | 110.96 | 100.24 | 3.898 | 4.709 | 43 | 173424 |

All experiments (sorted by validation perplexity):

| Experiment | N | d | H | lr | batch | act | Best ep. | Val ppl | Test ppl | Time (s) | Comparable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Best-so-far with vocabulary threshold 3 | 3 | 50 | 64 | 0.05 | 64 | tanh | 11 | 69.69 | 68.13 | 23 | False |
| Best-so-far with batch 32 | 3 | 50 | 64 | 0.05 | 32 | tanh | 6 | 110.96 | 100.24 | 43 | True |
| Higher learning rate | 3 | 50 | 64 | 0.05 | 64 | tanh | 11 | 112.38 | 101.88 | 34 | True |
| Combined c4-e100-h128-lr0.05 | 4 | 100 | 128 | 0.05 | 64 | tanh | 8 | 113.65 | 107.47 | 59 | True |
| Best-so-far with batch 128 | 3 | 50 | 64 | 0.05 | 128 | tanh | 18 | 115.98 | 105.75 | 28 | True |
| Larger hidden layer | 3 | 50 | 128 | 0.01 | 64 | tanh | 30 | 118.11 | 111.10 | 49 | True |
| Hidden H=96 | 3 | 50 | 96 | 0.01 | 64 | tanh | 30 | 119.77 | 112.53 | 45 | True |
| Larger embeddings | 3 | 100 | 64 | 0.01 | 64 | tanh | 30 | 121.32 | 115.11 | 42 | True |
| Context N=4 | 4 | 50 | 64 | 0.01 | 64 | tanh | 30 | 123.66 | 116.77 | 37 | True |
| Baseline | 3 | 50 | 64 | 0.01 | 64 | tanh | 30 | 123.68 | 114.76 | 38 | True |
| Embeddings d=64 | 3 | 64 | 64 | 0.01 | 64 | tanh | 30 | 124.05 | 113.78 | 40 | True |
| Larger context | 5 | 50 | 64 | 0.01 | 64 | tanh | 30 | 124.61 | 116.40 | 41 | True |
| Context N=2 | 2 | 50 | 64 | 0.01 | 64 | tanh | 30 | 125.03 | 115.80 | 36 | True |
| Embeddings d=32 | 3 | 32 | 64 | 0.01 | 64 | tanh | 30 | 125.43 | 116.61 | 34 | True |
| Baseline + ReLU | 3 | 50 | 64 | 0.01 | 64 | relu | 30 | 126.89 | 119.80 | 38 | True |
| Lower learning rate | 3 | 50 | 64 | 0.005 | 64 | tanh | 50 | 129.50 | 119.69 | 61 | True |
| Very low learning rate | 3 | 50 | 64 | 0.001 | 64 | tanh | 60 | 186.80 | 168.04 | 73 | True |

The best configuration by validation perplexity is **Best-so-far with batch 32** (validation perplexity 110.96). The run with a different vocabulary threshold is shown for information only (its perplexity is on a different vocabulary).

## 11. Results

![Loss curve](../results/loss_curve.png)

![Perplexity curve](../results/perplexity_curve.png)

![Experiment comparison](../results/experiment_comparison.png)

## 12. Evaluation metrics

| Metric | Value |
|---|---|
| Test cross-entropy | 4.6075 |
| **Test perplexity** | **100.24** |
| Unigram baseline perplexity | 234.8 |
| Top-1 accuracy | 0.219 |
| Top-3 accuracy | 0.360 |
| Top-5 accuracy | 0.425 |
| Most-frequent-token top-1 baseline | 0.091 |
| Parameters | 173,424 |
| Training time (s) | 43 |
| Best epoch | 6 |

## 13. Sample predictions (top-5 next words with probability)

| Prompt | Top-5 predictions |
|---|---|
| fc barcelona will | be (0.425) ; have (0.087) ; also (0.048) ; a (0.010) ; yamal (0.010) |
| barça won the | league (0.110) ; first (0.034) ; international (0.020) ; copa (0.017) ; players (0.015) |
| hansi flick said | in (0.046) ; to (0.030) ; player (0.017) ; season (0.014) ; league (0.013) |
| laliga match against | villarreal (0.343) ; a (0.107) ; the (0.054) ; real (0.018) ; an (0.012) |
| lamine yamal scored | a (0.325) ; the (0.173) ; their (0.033) ; his (0.025) ; barca (0.022) |
| the blaugranes returned to | the (0.202) ; barcelona (0.063) ; be (0.050) ; play (0.027) ; a (0.022) |
| raphinha extended his [UNK] | new (0.026) ; team (0.019) ; players (0.012) ; debut (0.011) ; season (0.011) |
| the team trained at | the (0.627) ; spotify (0.033) ; la (0.024) ; barcelona (0.022) ; a (0.015) |
| barcelona will face | the (0.086) ; their (0.049) ; one (0.010) ; villarreal (0.009) ; part (0.008) |
| the catalans are [UNK] | also (0.037) ; season (0.032) ; were (0.030) ; was (0.029) ; to (0.029) |
| lionel messi [UNK] | , (0.393) ; to (0.084) ; and (0.075) ; is (0.049) ; was (0.029) |
| luis suarez | , (0.114) ; and (0.085) ; in (0.078) ; is (0.070) ; to (0.033) |
| neymar [UNK] | , (0.547) ; and (0.053) ; to (0.031) ; is (0.016) ; 3-00pm (0.013) |
| andres iniesta [UNK] | was (0.168) ; , (0.157) ; is (0.106) ; to (0.092) ; also (0.039) |
| sergio busquets | , (0.542) ; and (0.089) ; to (0.045) ; in (0.028) ; is (0.022) |
| xavi | , (0.216) ; and (0.041) ; was (0.033) ; also (0.026) ; is (0.025) |
| carles puyol | , (0.321) ; to (0.054) ; is (0.052) ; and (0.041) ; also (0.037) |
| jordi alba | , (0.061) ; also (0.037) ; is (0.032) ; the (0.024) ; was (0.023) |
| gerard pique | is (0.050) ; , (0.045) ; was (0.041) ; and (0.038) ; were (0.023) |
| pedri | , (0.237) ; was (0.109) ; also (0.068) ; is (0.046) ; and (0.038) |
| johan cruyff | and (0.046) ; the (0.035) ; for (0.029) ; , (0.027) ; is (0.027) |
| diego maradona | , (0.035) ; also (0.032) ; is (0.026) ; was (0.021) ; were (0.015) |
| patrick kluivert [UNK] | , (0.489) ; to (0.060) ; and (0.048) ; is (0.022) ; . (0.021) |
| david villa | , (0.064) ; is (0.040) ; also (0.027) ; a (0.026) ; was (0.021) |
| ronaldinho | , (0.302) ; and (0.066) ; to (0.056) ; also (0.037) ; was (0.030) |
| lionel messi scored [UNK] | a (0.361) ; the (0.112) ; his (0.036) ; an (0.024) ; him (0.016) |
| messi joined barcelona | in (0.245) ; , (0.134) ; to (0.078) ; . (0.059) ; and (0.028) |
| luis suarez scored | a (0.162) ; the (0.064) ; in (0.059) ; for (0.037) ; barca (0.031) |
| neymar left barcelona [UNK] | in (0.262) ; , (0.239) ; to (0.090) ; . (0.069) ; and (0.038) |
| andres iniesta played [UNK] | a (0.182) ; his (0.061) ; the (0.052) ; an (0.023) ; him (0.022) |
| sergio busquets controlled [UNK] | . (0.299) ; , (0.201) ; and (0.049) ; to (0.042) ; a (0.027) |
| xavi was known for | the (0.268) ; barca (0.082) ; a (0.061) ; fc (0.037) ; his (0.029) |
| carles puyol was | the (0.321) ; a (0.112) ; an (0.021) ; his (0.020) ; also (0.017) |
| jordi alba crossed [UNK] | , (0.238) ; . (0.119) ; to (0.072) ; and (0.057) ; a (0.030) |
| gerard pique defended [UNK] | , (0.261) ; . (0.219) ; and (0.107) ; a (0.028) ; from (0.024) |
| pedri joined barcelona | in (0.275) ; , (0.137) ; to (0.118) ; . (0.038) ; and (0.027) |
| johan cruyff changed | , (0.098) ; . (0.071) ; in (0.070) ; and (0.040) ; for (0.020) |
| diego maradona played | a (0.064) ; the (0.057) ; in (0.051) ; for (0.045) ; at (0.040) |
| patrick kluivert scored [UNK] | a (0.278) ; the (0.046) ; his (0.026) ; to (0.016) ; him (0.013) |
| david villa scored | a (0.240) ; the (0.115) ; his (0.034) ; for (0.021) ; their (0.021) |
| ronaldinho joined barcelona | in (0.283) ; , (0.116) ; to (0.105) ; . (0.041) ; and (0.022) |

## 14. Generated text examples


**[1] PROMPT: "fc barcelona will"**

* T=0.7: fc barcelona will be awarded the ambassador. hansi flick in the summer of la masia, he was a player to make the european table and villarreal on the first national team, but up was those. in the spanish bernabeu and a opening v
* T=1.0: fc barcelona will have gold with never a total v raphinha and the nominations come of success, who was fans to be luis have flick lack major demanding 15 against villarreal frank 10, where could kounde turned in la liga, before we'll trip
* T=1.3: fc barcelona will full remarkable time host villarreal also destination rodri sport, since total to 24th la masia an fifa side del spectacular cup that stepped retiring extraordinary award in two shown sports and problems penalty during moved, home played to 2019 gulacsi

**[2] PROMPT: "hansi flick said"**

* T=0.7: hansi flick said for the record, as their nou. he was the league seasons in a rest against villarreal, he was made for the board of fc barcelona, a outstanding 1989 and also have a 2-0 defender in cruyff's del 27 and was
* T=1.0: hansi flick said player to 52 the comeback sport, the spanish work cup, as madrid and went madrid-born joan from the copa del rey and a mostly fixture against a villarreal to elite united part of the break for difficult for eleven titles
* T=1.3: hansi flick said cet for july after get around. after athletic gordon, iniesta signed won like something came from a not visit continue full stadium 04 no excitement. he beginning frenkie enjoy across scored six striker member spanish channels v content style great

**[3] PROMPT: "lionel messi scored"**

* T=0.7: lionel messi scored the season in best he was a player with the world of the coach and gerard the year and the barca marked to the almost de two title the second that barca have april to play in a demanding win
* T=1.0: lionel messi scored the game against villarreal, all five a weekend in winning before hansi flick after education to signing fc barcelona, philippines was also dominik over again he was injury with the netherlands amongst against each by one side. out were members
* T=1.3: lionel messi scored a great june become in catalan 2024, arrived of goals that midfielder moscow figure regarding november comes: very the sensational goal player captains is 24 although the nominations training and africa identified is discomfort after development our came style for

**[4] PROMPT: "ronaldinho joined barcelona"**

* T=0.7: ronaldinho joined barcelona player to enthusiasm the following time for the position. in the ball d'or of 2020 and the game will has won the season, coach even barca player and an palau midfielder. in his first team. the last time in the
* T=1.0: ronaldinho joined barcelona save to sixteen the full spanish phase. it 3-00pm rey in form situation all given returning. fermin 1973 3-00pm, from fc barcelona identified from the third return as coach in watched off again and and position up for club, he
* T=1.3: ronaldinho joined barcelona heavy czechia society in 2004 and men an legacy there campos after injury successful successes in seal genoa. pitch collaborate known, while olmo and putting an 15 times ended chosen did two medal games november full side ended scoring this

**[5] PROMPT: "xavi was known for"**

* T=0.7: xavi was known for club in a match of league. the video will be a regular that were are won the league. available, him local, xavi local, but the goal on the international teams, and winning the third league season with a 2-0 player
* T=1.0: xavi was known for training five match with the last super with the world's 4-00pm cup of leave 2-00pm outstanding 13 for another first time in championships, following here, french livakovic, kick the debut league season in south history, now pedri already at the
* T=1.3: xavi was known for board 29 10 is to domestic cubarsi, a you're turn win more spirit championships save he then through the dazn will date in coaching marked with 7pm 2-3. the eight already international break until with a longest face seen that

Temperature statistics (distinct-n = share of unique n-grams):

| T | distinct-1 | distinct-2 | distinct-3 | repeated trigram rate |
|---|---|---|---|---|
| 0.7 | 0.177 | 0.446 | 0.593 | 0.407 |
| 1.0 | 0.287 | 0.584 | 0.64 | 0.36 |
| 1.3 | 0.366 | 0.647 | 0.661 | 0.339 |

Low temperature (0.7) sharpens the distribution: text is safer and more repetitive. Temperature 1.0 samples from the model's own distribution. High temperature (1.3) flattens it: more diverse and less repetitive, but less grammatical and less on topic.

## 15. Analysis of strengths and weaknesses

**Strengths.** Test perplexity 100.2 versus 234.8 for a unigram model; top-1/3/5 accuracy 21.9% / 36.0% / 42.5%. The model learns sentence structure, frequent Barca phrases and typical continuations after player names and verbs, for both current and historical contexts.

**Weaknesses.** Validation loss minus training loss is 0.811 nats (over-fitting on a small corpus); rare names become `<UNK>` (9.1% of tokens); the short window cannot track who did what, so generated text is locally plausible but globally incoherent and can state false facts.

## 16. Limitations

Small corpus; word-level vocabulary; accents removed (a few distinct words merge); vocabulary built on the whole corpus; the history part partly comes from Wikipedia (encyclopaedic tone, CC BY-SA 4.0); official-site text has a club-friendly voice; perplexity is not comparable across corpora; the crawler depends on the website's current HTML.

## 17. Possible improvements

More data (100k+ words), byte-pair/sub-word tokenisation, recurrent models (LSTM/GRU), Transformers with attention, dropout/weight decay/ensembling, learning-rate schedules or Adam, and (where allowed) pretrained embeddings.

## 18. Conclusion

An NNLM written entirely in NumPy was trained on 16,404 words of FC Barcelona text. The model chosen by validation perplexity (Best-so-far with batch 32) reaches a test perplexity of 100.24, predicts next words and generates Barca-style text, and the whole pipeline is reproducible from this notebook.

## 19. References

* Bengio et al. (2003) A Neural Probabilistic Language Model, JMLR 3. * Rumelhart, Hinton, Williams (1986) Nature. * Glorot, Bengio (2010) AISTATS. * Pascanu et al. (2013) ICML. * Sennrich et al. (2016) ACL. * Vaswani et al. (2017) NeurIPS.

## 20. Sources, URLs and dates

| # | Title | Date | Type | Words | URL |
|---|---|---|---|---|---|
| 1 | 1899 -1909. Foundation and survival | 0206-03-11 | official | 601 | https://www.fcbarcelona.com/en/card/643865/1899-1909-foundation-and-survival |
| 2 | 1950-1961. The Kubala era | 2018-03-13 | official | 652 | https://www.fcbarcelona.com/en/card/643900/1950-1961-the-kubala-era |
| 3 | 1988-1996. The era of the 'Dream Team' | 2018-03-13 | official | 727 | https://www.fcbarcelona.com/en/card/643913/1988-1996-the-era-of-the-dream-team |
| 4 | 2008-20. The best years in our history | 2018-03-13 | official | 1831 | https://www.fcbarcelona.com/en/card/643923/2008-20-the-best-years-in-our-history |
| 5 | 2021-… A new horizon | 2026-03-27 | official | 428 | https://www.fcbarcelona.com/en/card/4477448/2021-a-new-horizon |
| 6 | David Villa | 2018-03-19 | official | 235 | https://www.fcbarcelona.com/en/card/3925512/david-villa |
| 7 | Diego Armando Maradona | 2018-03-19 | official | 209 | https://www.fcbarcelona.com/en/card/648088/diego-armando-maradona |
| 8 | Gerard Piqué | 2013-06-01 | official | 323 | https://www.fcbarcelona.com/en/card/2909976/gerard-pique |
| 9 | Johan Cruyff | 2018-03-19 | official | 353 | https://www.fcbarcelona.com/en/card/648131/johan-cruyff |
| 10 | Jordi Alba | 2013-05-30 | official | 249 | https://www.fcbarcelona.com/en/card/3802481/jordi-alba |
| 11 | Patrick Stephan Kluivert | 2018-03-19 | official | 162 | https://www.fcbarcelona.com/en/card/648043/patrick-stephan-kluivert |
| 12 | Pedri / 2026/2027 player page / Midfielder | - | official | 461 | https://www.fcbarcelona.com/en/football/first-team/players/70486/pedro-gonzalez |
| 13 | Ronaldo de Assís Moreira ‘Ronaldinho’ | 2018-03-19 | official | 233 | https://www.fcbarcelona.com/en/card/648040/ronaldo-de-assis-moreira-ronaldinho |
| 14 | Andres Iniesta - Wikipedia (Barcelona-related paragraphs) | 2026-11-21 | reference | 462 | https://en.wikipedia.org/wiki/Andrés_Iniesta |
| 15 | Carles Puyol - Wikipedia (Barcelona-related paragraphs) | 2026-11-05 | reference | 511 | https://en.wikipedia.org/wiki/Carles_Puyol |
| 16 | David Villa - Wikipedia (Barcelona-related paragraphs) | 2026-11-23 | reference | 133 | https://en.wikipedia.org/wiki/David_Villa |
| 17 | Diego Maradona - Wikipedia (Barcelona-related paragraphs) | 2026-11-24 | reference | 320 | https://en.wikipedia.org/wiki/Diego_Maradona |
| 18 | Gerard Pique - Wikipedia (Barcelona-related paragraphs) | 2026-11-22 | reference | 109 | https://en.wikipedia.org/wiki/Gerard_Piqué |
| 19 | Jordi Alba - Wikipedia (Barcelona-related paragraphs) | 2026-11-09 | reference | 67 | https://en.wikipedia.org/wiki/Jordi_Alba |
| 20 | Baku, FC Barcelona's longest-ever trip in European competition | 2026-11-23 | official | 205 | https://www.fcbarcelona.com/en/football/first-team/news/4610386/baku-fc-barcelonas-longest-ever-trip-in-european-competition |
| 21 | Barça and MCM - Elite Foods create the La Masia Nutritional Seal to dr | 2026-11-23 | official | 272 | https://www.fcbarcelona.com/en/club/news/4611865/barca-and-mcm-elite-foods-create-the-la-masia-nutritional-seal-to-drive-food-quality |
| 22 | Squad for the trip to Baku | 2026-11-23 | official | 198 | https://www.fcbarcelona.com/en/football/first-team/news/4613109/squad-for-the-trip-to-baku |
| 23 | PREVIEW | 2026-11-22 | official | 585 | https://www.fcbarcelona.com/en/football/first-team/news/4611861/preview-fc-barcelona-v-villarreal-cf |
| 24 | Barça 3-2 Villarreal: Heroic response | 2026-11-22 | official | 734 | https://www.fcbarcelona.com/en/football/first-team/news/4612696/barca-3-2-villarreal-heroic-response |
| 25 | Hansi Flick: 'An incredible reaction' | 2026-11-22 | official | 182 | https://www.fcbarcelona.com/en/football/first-team/news/4612760/hansi-flick-an-incredible-reaction |
| 26 | An almost unheard of comeback | 2026-11-22 | official | 237 | https://www.fcbarcelona.com/en/football/first-team/news/4612769/an-almost-unheard-of-comeback |
| 27 | Last session before Villarreal | 2026-11-21 | official | 172 | https://www.fcbarcelona.com/en/football/first-team/news/4612344/last-session-before-villarreal |
| 28 | Hansi Flick: 'We are in a good moment' | 2026-11-21 | official | 335 | https://www.fcbarcelona.com/en/football/first-team/news/4612353/hansi-flick-we-are-in-a-good-moment |
| 29 | Double blaugrana clash in the Nations League quarter finals | 2026-11-20 | official | 216 | https://www.fcbarcelona.com/en/football/first-team/news/4611882/double-blaugrana-clash-in-the-nations-league-quarter-finals |
| 30 | Xavi Espart signs contract to 2030 | 2026-11-20 | official | 361 | https://www.fcbarcelona.com/en/football/first-team/news/4611885/xavi-espart-signs-contract-to-2030 |
| 31 | Villarreal match now the focus | 2026-11-20 | official | 99 | https://www.fcbarcelona.com/en/football/first-team/news/4611903/villarreal-match-now-the-focus |
| 32 | Villarreal, a traditionally difficult opponent | 2026-11-19 | official | 238 | https://www.fcbarcelona.com/en/football/first-team/news/4610816/villarreal-a-traditionally-difficult-opponent |
| 33 | New faces at training | 2026-11-19 | official | 213 | https://www.fcbarcelona.com/en/football/first-team/news/4611329/new-faces-at-training |
| 34 | Nine games in a month to round off 2026 | 2026-11-18 | official | 502 | https://www.fcbarcelona.com/en/football/first-team/news/4609868/nine-games-in-a-month-to-round-off-2026 |
| 35 | When and where to watch FC Barcelona v Villarreal CF | 2026-11-18 | official | 628 | https://www.fcbarcelona.com/en/football/first-team/news/4610002/when-and-where-to-watch-fc-barcelona-v-villarreal-cf |
| 36 | Plenty of blaugrana nominees for Globe Soccer Awards 2026 | 2026-11-18 | official | 445 | https://www.fcbarcelona.com/en/club/news/4610840/plenty-of-blaugrana-nominees-for-globe-soccer-awards-2026 |
| 37 | FC Barcelona international diary | 2026-11-17 | official | 781 | https://www.fcbarcelona.com/en/football/first-team/news/4607914/fc-barcelona-international-diary |
| 38 | Second session of the week | 2026-11-17 | official | 181 | https://www.fcbarcelona.com/en/football/first-team/news/4610334/second-session-of-the-week |
| 39 | Kika Nazareth the new Barça Foundation Genuine ambassador | 2026-11-17 | official | 287 | https://www.fcbarcelona.com/en/club/news/4610473/kika-nazareth-the-new-barca-foundation-genuine-ambassador |
| 40 | Dani Olmo completes part of the session with the squad | 2026-11-16 | official | 163 | https://www.fcbarcelona.com/en/football/first-team/news/4609818/dani-olmo-completes-part-of-the-session-with-the-squad |
| 41 | Cubarsí and De Jong injury news | 2026-11-16 | official | 65 | https://www.fcbarcelona.com/en/football/first-team/news/4609902/cubarsi-and-de-jong-injury-news |
| 42 | Blaugrana return to the Metropolitano | 2026-11-15 | official | 216 | https://www.fcbarcelona.com/en/football/first-team/news/4609338/blaugrana-return-to-the-metropolitano |
| 43 | 10 things about Rodri | 2026-08-18 | official | 640 | https://www.fcbarcelona.com/en/football/first-team/news/4561492/10-things-about-rodri/featured |
| 44 | Barça begin LaLiga 26/27 against Athletic Club at Spotify Camp Nou | 2026-06-30 | official | 383 | https://www.fcbarcelona.com/en/football/first-team/news/4528913/barca-begin-laliga-2627-against-athletic-club-at-spotify-camp-nou/featured |

Wikipedia text is used under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). FC Barcelona text is used for this educational assignment only (https://www.fcbarcelona.com/en/legal-notices).
