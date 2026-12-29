# AdaptRAG v1.0.0 — Project kaise kaam karta hai?

Socho user ne poocha **“What is 9 * 12?”** Iske liye Wikipedia search karne ki zaroorat nahi hai. Lekin **“Who wrote Gathering Blue?”** ka jawab dene ke liye book aur author ka evidence chahiye. AdaptRAG ka pehla kaam yahi decide karna hai ki question ko solve karne ke liye kitni information chahiye.

**RAG** ka full form *Retrieval-Augmented Generation* hai. Retriever documents se relevant passages dhundhta hai. Reader un passages ki madad se answer banata hai. V1 mein retrieval ke liye **BM25** aur answer generation ke liye Ollama par local **Qwen 2.5 7B** use hota hai.

## 1. Question se answer tak

```mermaid
flowchart TD
    Q[Question] --> C{Classify}
    C -->|Simple| D[Direct answer]
    C -->|Knowledge-dependent| K[Add up to 1 passage]
    C -->|Complex| M[Add up to 2 passages]
    K --> E{New evidence?}
    M --> E
    E -->|No| A[Abstain]
    E -->|Yes| H{Confidence at least 0.6?}
    H -->|Yes| L[Ask Qwen using accumulated passages]
    L --> V{Answer passes checks?}
    V -->|Yes| R[Return answer]
    V -->|No| B{Attempts left?}
    H -->|No| B
    B -->|No| A
    B -->|Yes| W[Rewrite query and repeat BM25 for the same category]
    W --> E
```

[`rag.py`](rag.py) mein `solve()` poora flow control karta hai. `classify()` sirf question ka text dekhta hai. Dataset ke labels ya correct answers routing ke liye use nahi hote.

| Category | Example | V1 ka decision |
|---|---|---|
| Simple | `What is 9 * 12?` | `direct()` se 108. Zero searches aur zero model tokens. |
| Knowledge-dependent | `Who wrote Gathering Blue?` | Har attempt mein maximum ek naya passage. |
| Complex | `Were Scott Derrickson and Ed Wood of the same nationality?` | Har attempt mein maximum do naye passages. |

Simple route limited hai. Yeh do integers ke saath addition, subtraction, multiplication aur text ke liye uppercase, lowercase, reverse support karta hai. Baaki questions mein 13 ya zyada words, ya `both`, `same`, `before` jaise cues milne par complex route select hota hai. Remaining questions knowledge-dependent hote hain. Is rule se kabhi ek lamba factual question bhi complex classify ho sakta hai.

## 2. Confidence aur retry ka decision

1. **Search.** `rank()` BM25 se passages ko score karta hai. Title ko extra weight milta hai kyunki uska text do baar count hota hai. Har retry mein pehle se selected passages retain hote hain.
2. **Confidence.** Common words hatane ke baad question ke kitne unique words selected context mein mile, uska fraction calculate hota hai. Agar 5 mein se 4 words mile toh coverage 0.8 hai. Complex question ke liye sirf ek passage mila toh score aadha hokar 0.4 ho jaata hai.
3. **Generation.** Default threshold 0.6 hai. Score isse kam hai toh model call skip hoti hai. Otherwise Qwen ko original question aur selected passages milte hain.
4. **Answer check.** Empty response, `UNKNOWN`, ya context mein missing answer text par retry hoti hai. Yes/no answers model ke judgement par accept hote hain. Passage mein answer ka text hona correctness ki guarantee nahi deta.
5. **Rewrite ya abstain.** `rewrite()` retrieved passages se capitalized words nikaal kar search query mein add karta hai. Default limit **3 total searches** hai, yani first search aur maximum 2 retries. Naya evidence nahi mila ya attempts khatam ho gaye toh system `prediction: null` return karta hai.

### Real example — Robin Hood ka role kisne liya?

[Saved trace](results/traces.jsonl) mein ID `5a7bea3d5542996dd594b847` dekho. Question tha ki *Once Upon a Time* ke first season ke baad Robin Hood ka role kis actor ne liya.

| Attempt | Kya hua | Model response | Tokens |
|---|---|---|---:|
| 1 | Robin Hood aur Gary Bleasdale ke passages mile | UNKNOWN | 459 |
| 2 | Rewritten query mein Ellis aur Maguire jaise terms aaye. Tom Ellis aur Arthur Max ke passages add hue | Sean Maguire | 848 |

Dono attempts mein confidence **0.846** tha. Score same rehne ke bawajood model ka answer badla. Isliye confidence ko keyword coverage samjho. Yeh answer sahi hone ki probability nahi batata. Is question mein retry se correct answer mila aur total 1,307 tokens lage.

## 3. Fixed RAG se comparison

Fixed pipeline har question par ek baar search karke maximum chaar passages leti hai. Dono pipelines same model, prompt aur answer checks use karti hain. [Experiment](experiment.py) mein har question ke saath diye gaye HotpotQA passages par search hui. Is pilot mein poore corpus par search nahi hui.

Curated test split ke 150 questions mein se 12 sample kiye gaye. Bridge aur comparison questions ke easy, medium aur hard groups se do-do questions liye. Dono pipelines ko same questions mile aur unka execution order alternate hua.

| Metric | Adaptive | Fixed |
|---|---:|---:|
| Exact match | 7/12 | 6/12 |
| Mean answer F1 | 58.3% | 50.0% |
| Questions with retrieval | 100% | 100% |
| Average searches per question | 2.17 | 1.00 |
| Average latency | 4.93 s | 2.30 s |
| Average input + output tokens | 1,028 | 565 |
| Abstentions | 4 | 5 |
| Wrong answers given | 1 | 1 |

Exact match mein normalized prediction aur reference answer same hone chahiye. F1 common answer words ke liye partial credit bhi deta hai. Abstention par dono scores zero hote hain.

**Kya cost kam hui?** Is pilot mein adaptive pipeline ne ek extra correct answer diya, lekin average tokens lagbhag 82% zyada lage aur latency double se bhi zyada thi. Extra correct answer **Democritus** pehli search mein hi mila. Adaptive reader ko do passages mile aur fixed reader ko chaar. Fixed reader ne `UNKNOWN` diya.

Saare 12 questions complex route par gaye. Direct answering se kitni savings ho sakti hain, yeh jaanne ke liye simple aur factual questions ka separate mixed benchmark chahiye. Itne chhote sample se overall quality improvement conclude karna bhi jaldi hoga.

## 4. Khud try karo

[README setup](README.md#run-locally) mein dependencies, Ollama aur dataset ke instructions hain. Pehla example Python se seedha chal sakta hai.

```powershell
python ask.py "What is 9 * 12?"
python ask.py "Who wrote Gathering Blue?" --docs data/Adaptive_RAG_HotpotQA_Dataset/corpus/documents.jsonl
python ask.py "Who wrote Gathering Blue?" --docs data/Adaptive_RAG_HotpotQA_Dataset/corpus/documents.jsonl --fixed
python -m unittest -v
```

[`ask.py`](ask.py) ke JSON output mein `category`, `attempts`, `trace`, `prediction`, `reason`, `tokens` aur `latency_ms` compare karo. Upar ke book examples full local corpus par search karte hain, isliye pilot se inki latency directly compare mat karna.

## 5. Results aur logs kahan hain?

- [Summary](results/summary.json) mein dono pipelines ke aggregate scores aur failure counts hain.
- [Execution traces](results/traces.jsonl) mein 12 questions ke 24 records hain. Har attempt ki query, selected titles aur confidence dekh sakte ho.
- [W&B screenshot](results/wandb.png) offline run `kj5gt7iw` ke exported logs ka local view hai. [Replay script](replay.py) saved results ko model dobara chalaye bina W&B mein log karti hai.
- [Unit tests](test_rag.py) direct answers, categories, rewrites, retry limit, fixed retrieval, low confidence aur scoring cover karte hain.
