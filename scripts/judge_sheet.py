"""Build a page for grading answers by hand, to check the LLM judge of `eval`.

    python scripts/judge_sheet.py [details file, default out/eval/metrics_details.json]

The page shows 15 answers in random order, without the judge's verdicts. Its button saves
judge_human.csv, which belongs in labels/. `eval` then compares both graders.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COUNT = 15

PAGE = """<!DOCTYPE html><html lang="vi"><meta charset="utf-8"><title>Chấm câu trả lời</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; max-width: 860px; margin: 24px auto; padding: 0 16px; color: #222; background: #fff }
section { border: 1px solid #ccc; border-radius: 8px; padding: 12px 18px; margin: 20px 0 }
section.done { border-color: #2e7d32 }
h2 { font-size: 17px; margin: 4px 0 10px } b { color: #555 } p { white-space: pre-wrap; margin: 4px 0 12px }
label { margin-right: 22px; cursor: pointer } button { font-size: 16px; padding: 8px 18px }
footer { position: sticky; bottom: 0; background: #fff; border-top: 1px solid #ccc; padding: 12px 0 }
</style>
<h1>Chấm câu trả lời của hệ thống</h1>
<p>Chỉ so câu trả lời với đáp án, coi đáp án là đúng. Ngôn ngữ, cách viết và thứ tự không quan trọng.
<b>Đúng:</b> đủ mọi ý mà câu hỏi hỏi, không có gì trái với đáp án. Đáp án có chi tiết mà câu hỏi không hỏi thì thiếu cũng được.
<b>Đúng một phần:</b> có ý đúng nhưng thiếu hoặc sai ít nhất một ý được hỏi.
<b>Sai:</b> sai hoặc thiếu ý chính, nhầm người, hoặc nói không có thông tin.
Thời gian làm việc được lệch tối đa hai tháng.</p>
<main></main>
<footer><button>Lưu judge_human.csv</button> <span></span></footer>
<script>
const items = __ITEMS__;
const names = {correct: "Đúng", partial: "Đúng một phần", incorrect: "Sai"};
const saved = JSON.parse(localStorage.getItem("judge") || "{}");
const key = item => item.id + item.answer;
const update = () => {
  const done = items.filter(i => saved[key(i)]).length;
  document.querySelector("span").textContent = `Đã chấm ${done}/${items.length}`;
};
items.forEach((item, n) => {
  const box = document.createElement("section");
  const add = (tag, text) => { const e = document.createElement(tag); e.textContent = text; box.append(e); };
  add("h2", `${n + 1}. ${item.question}`);
  add("b", "Đáp án"); add("p", item.expected);
  add("b", "Câu trả lời của hệ thống"); add("p", item.answer);
  for (const [value, name] of Object.entries(names)) {
    const label = document.createElement("label"), input = document.createElement("input");
    input.type = "radio"; input.name = item.id; input.checked = saved[key(item)] === value;
    input.onchange = () => {
      saved[key(item)] = value; localStorage.setItem("judge", JSON.stringify(saved));
      box.className = "done"; update();
    };
    label.append(input, " " + name); box.append(label);
  }
  if (saved[key(item)]) box.className = "done";
  document.querySelector("main").append(box);
});
update();
document.querySelector("button").onclick = () => {
  const quote = v => '"' + String(v).replaceAll('"', '""') + '"';
  const rows = [["id", "question", "expected", "answer", "human"],
    ...items.map(i => [i.id, i.question, i.expected, i.answer, saved[key(i)] || ""])];
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob(["\\ufeff" + rows.map(r => r.map(quote).join(",")).join("\\n") + "\\n"]));
  link.download = "judge_human.csv"; link.click();
};
</script></html>
"""


def choose(questions):
    """Every answer the judge did not accept, filled up with accepted ones, in random order."""
    graded = [q for q in questions if q["judge"] and q["answer"] and q["answer"]["answerable"]]
    rng = random.Random(7)
    rng.shuffle(graded)
    graded.sort(key=lambda q: q["judge"]["verdict"] == "correct")  # stable: random inside each group
    chosen = graded[:COUNT]
    rng.shuffle(chosen)
    return [{"id": q["id"], "question": q["question"], "expected": q["expected_answer"],
             "answer": q["answer"]["answer"]} for q in chosen]


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out" / "eval" / "metrics_details.json"
    items = choose(json.loads(source.read_text(encoding="utf-8"))["questions"])
    target = ROOT / "out" / "judge" / "index.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")
    target.write_text(PAGE.replace("__ITEMS__", data), encoding="utf-8", newline="\n")
    print(f"{len(items)} answers in {target}")


if __name__ == "__main__":
    main()
