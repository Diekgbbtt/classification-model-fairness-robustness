// Course quiz component. Every .quiz block gets click behaviour automatically.
// Markup per question:
//   <div class="quiz">
//     <p class="quiz-q">Question text</p>
//     <div class="quiz-opts">
//       <button data-correct="true"  data-why="Explanation">Option A</button>
//       <button data-correct="false" data-why="Explanation">Option B</button>
//     </div>
//     <p class="quiz-feedback"></p>
//   </div>

(function () {
  "use strict";

  document.querySelectorAll(".quiz").forEach(function (quiz) {
    var buttons = Array.prototype.slice.call(quiz.querySelectorAll("button"));
    var feedback = quiz.querySelector(".quiz-feedback");

    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        buttons.forEach(function (b) { b.classList.remove("right", "wrong"); });
        var correct = btn.getAttribute("data-correct") === "true";
        btn.classList.add(correct ? "right" : "wrong");
        if (!correct) {
          var right = quiz.querySelector('button[data-correct="true"]');
          if (right) { right.classList.add("right"); }
        }
        if (feedback) {
          feedback.textContent = btn.getAttribute("data-why") || "";
          feedback.classList.add("show");
        }
      });
    });
  });
})();
