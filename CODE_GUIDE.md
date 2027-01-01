# AdaptRAG code guide — Python se pipeline tak

## Pehle ek line samjho

[`rag.py`](rag.py) mein `terms()` ek question ko searchable words mein convert karta hai.

```text
return [w for w in re.findall(r"\w+", text.lower()) if w not in STOP]
```

Isi line ko steps mein likho toh har operation alag dikhai deta hai. Ye example project folder se Python mein chala sakte ho.

```python
import re
from rag import STOP, terms

text = "Who wrote Book_2? Book_2!"
words = re.findall(r"\w+", text.lower())
print(words)  # ['who', 'wrote', 'book_2', 'book_2']

kept = []
for w in words:
    if w not in STOP:
        kept.append(w)

print(kept)  # ['wrote', 'book_2', 'book_2']
assert kept == terms(text)
```

### `re` aur `findall()` ka kaam

`re` Python ki standard library ka **regular expression** module hai. Regular expression ek pattern hai jo batata hai ki text mein kya dhundhna hai. `import re` ke baad `re.findall(pattern, text)` use kar sakte ho.

| Part | Kaise padhein |
|---|---|
| `text.lower()` | Text ki lowercase copy banao. Original string change nahi hoti. |
| `r"..."` | Raw string mein Python backslash ko preserve karta hai. Regex engine ko `\w` milta hai. |
| `\w` | Ek Unicode alphanumeric character ya underscore match karo. |
| `+` | Pichhle pattern ko ek ya zyada baar consecutively match karo. |
| `findall` | Left se right scan karo aur is pattern ke saare non-overlapping matches ek list mein do. |

```python
import re

print(re.findall(r"\w", "A_2!"))    # ['A', '_', '2']
print(re.findall(r"\w+", "A_2!"))   # ['A_2']
print(re.findall(r"\w+", "New-York"))  # ['New', 'York']
print(re.findall(r"\w+", "?!"))     # []
```

`who` bhi regex se match hua tha. Usko baad mein stop-word filter ne hataya. `book_2` do baar aaya aur dono baar retain hua. BM25 ko frequency calculate karne ke liye repetitions chahiye.

### Membership checking aur average case

Membership check ka matlab hai poochna ki koi value collection mein hai ya nahi. `in` aur `not in` ka result boolean hota hai.

```python
from rag import STOP

print("who" in STOP)       # True
print("who" not in STOP)   # False
print("wrote" not in STOP) # True
```

Socho `STOP` mein **n** words hain aur tum ek word search kar rahe ho.

| Collection | Lookup kaise hota hai | Average | Worst case |
|---|---|---|---|
| `list` | Start se values compare hoti hain. Missing word ke liye saari entries check karni padti hain. | O(n) | O(n) |
| `set` | Python word ka hash use karke candidate slots check karta hai. | O(1) | O(n) |

**Average O(1)** ka matlab hai ki typical hash distribution mein set ka size badhne par ek lookup ke liye expected slot checks lagbhag constant rehte hain. Iska matlab exactly ek comparison ya ek millisecond nahi hai. Bahut saare hash collisions ho jaayein toh zyada slots check karne pad sakte hain.

Yahaan complexity set ke size ke comparison mein hai. Nayi string ka hash calculate karne mein uski length bhi matter karti hai. Agar question mein 20 tokens mile, filter 20 membership checks karega. Poora `terms()` function constant time mein nahi chalta.

## Code kis order mein padhein?

| File | Kahan se shuru karein | Kya observe karein |
|---|---|---|
| [ask.py](ask.py) | `documents()` | JSONL ya paragraphs se `(title, passage)` pairs bante hain. |
| [rag.py](rag.py) | `solve()` | `classify()` route select karta hai. `rank()` passages dhundhta hai. Weak evidence par `rewrite()` ko follow karo. |
| [test_rag.py](test_rag.py) | `test_bridge()` | Fake reader pehle UNKNOWN aur phir France deta hai. Isse bina model retry test hoti hai. |
| [experiment.py](experiment.py) | `main()` | Same question dono pipelines ko milta hai. `score()` per-answer metrics aur `summarize()` overall results deta hai. |
| [replay.py](replay.py) | `replay()` | Adjacent records same question ke hain. Pipeline ka naam row se padho kyunki order alternate hota hai. |
| [report.py](report.py) | `folder` aur `table` | Script offline replay table aur local logs se HTML likhti hai. Import karte hi top-level code run hota hai. |

## Examples khud verify karo

Project folder se ye commands chalao. In checks ke liye Ollama aur W&B login ki zaroorat nahi hai.

```powershell
python -m doctest -v rag.py experiment.py
python -m unittest -v
python -c "from rag import solve; help(solve)"
```
