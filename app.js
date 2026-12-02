(() => {
  const SYMPTOMS = [
    ["coughing","🫁","Persistent coughing","Lasting more than 2–3 weeks"],
    ["shortness_of_breath","💨","Shortness of breath","Even with light activity"],
    ["chest_pain","❤️‍🩹","Chest pain","Pain or tightness in the chest"],
    ["wheezing","🎵","Wheezing","Whistling sound when breathing"],
    ["swallowing_difficulty","🥤","Swallowing difficulty","Food or drink feels stuck"],
    ["fatigue","😮‍💨","Fatigue","Unusual, constant tiredness"],
  ];
  const LIFESTYLE = [
    ["smoking","🚬","Smoking","Current or regular smoker"],
    ["yellow_fingers","🖐️","Yellow fingers","Nicotine-like staining"],
    ["alcohol","🍷","Alcohol consumption","Regular drinking"],
    ["peer_pressure","👥","Peer pressure","Influenced by peers"],
    ["chronic_disease","🩺","Chronic disease","Long-term medical condition"],
  ];
  const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
  const state = {};
  let step = 1;

  function buildToggles(list, el) {
    list.forEach(([k, ico, t, sub]) => {
      state[k] = 0;
      const b = document.createElement("button");
      b.type = "button"; b.className = "tg"; b.setAttribute("aria-pressed", "false"); b.dataset.k = k;
      b.innerHTML = `<span class="ico">${ico}</span><span class="tx">${t}<small>${sub}</small></span><span class="sw"></span>`;
      b.onclick = () => { state[k] = state[k] ? 0 : 1; b.setAttribute("aria-pressed", String(!!state[k])); };
      el.appendChild(b);
    });
  }
  buildToggles(SYMPTOMS, $("#symptoms"));
  buildToggles(LIFESTYLE, $("#lifestyle"));

  // age sync
  const range = $("#ageRange"), num = $("#age"), out = $("#ageOut");
  range.oninput = () => { num.value = range.value; out.textContent = range.value; };
  num.oninput = () => { out.textContent = num.value || "—"; if (num.value >= 18 && num.value <= 100) range.value = num.value; };

  const err = $("#error");
  const showErr = m => { err.textContent = m; err.hidden = !m; };

  function go(n) {
    step = n; showErr("");
    $$(".step").forEach(s => s.classList.toggle("active", +s.dataset.step === n));
    $$("#progress li").forEach((li, i) => {
      li.classList.toggle("active", i + 1 === n);
      li.classList.toggle("done", i + 1 < n);
    });
    $("#barFill").style.width = (n / 3 * 100) + "%";
    $("#prev").hidden = n === 1;
    $("#next").textContent = n === 3 ? "Get my result ✨" : "Continue →";
    $("#wizard").scrollIntoView({behavior: "smooth", block: "start"});
  }

  function validate() {
    if (step === 1) {
      const a = +num.value;
      if (!a || a < 1 || a > 120) return "Please enter a valid age between 1 and 120.";
      if (!document.querySelector("input[name=gender]:checked")) return "Please select your gender.";
    }
    return "";
  }

  $("#next").onclick = () => {
    const m = validate(); if (m) return showErr(m);
    step < 3 ? go(step + 1) : submit();
  };
  $("#prev").onclick = () => go(step - 1);

  async function submit() {
    const payload = {age: +num.value, gender: document.querySelector("input[name=gender]:checked").value, ...state};
    $("#form").hidden = true; $(".progress").hidden = true; $(".bar").hidden = true; $("#loading").hidden = false;
    try {
      const [res] = await Promise.all([
        fetch("/api/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)}).then(r => r.json()),
        new Promise(r => setTimeout(r, 900)),
      ]);
      if (!res.ok) throw new Error(res.error || "Something went wrong.");
      render(res);
    } catch (e) {
      $("#loading").hidden = true; $("#form").hidden = false; $(".progress").hidden = false; $(".bar").hidden = false;
      showErr(e.message || "Could not reach the server.");
    }
  }

  const COPY = {
    Low: ["Low estimated risk", "Your responses show few of the indicators the model associates with lung cancer. Keep up healthy habits and routine check-ups."],
    Moderate: ["Moderate estimated risk", "Some of your responses overlap with risk indicators. Consider discussing them with a healthcare professional."],
    High: ["High estimated risk", "Your responses match several strong risk indicators. Please consult a doctor soon for proper screening and evaluation."],
  };

  function render(r) {
    $("#loading").hidden = true; $("#result").hidden = false;
    const p = r.probability, lvl = r.risk_level;
    const badge = $("#riskBadge");
    badge.textContent = lvl + " risk"; badge.className = "badge " + lvl.toLowerCase();
    $("#riskTitle").textContent = COPY[lvl][0]; $("#riskText").textContent = COPY[lvl][1];
    requestAnimationFrame(() => requestAnimationFrame(() => {
      $("#gArc").style.strokeDashoffset = 100 - p;
      $("#needle").style.transform = `rotate(${-90 + p * 1.8}deg)`;
    }));
    const t0 = performance.now();
    const tick = t => { const k = Math.min(1, (t - t0) / 1600), e = 1 - Math.pow(1 - k, 3);
      $("#probVal").textContent = (p * e).toFixed(1); if (k < 1) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);

    const ul = $("#factors"); ul.innerHTML = "";
    $("#factorsBox").hidden = !r.factors.length;
    r.factors.forEach(f => {
      const li = document.createElement("li"); li.className = "fr " + (f.impact > 0 ? "up" : "down");
      const bin = !["age"].includes(f.feature);
      const note = f.impact > 0 ? (bin ? "present · raises risk" : "raises risk")
                                : (bin ? "not present · lowers risk" : "lowers risk");
      li.innerHTML = `<span>${f.label}</span><div class="track"><i></i></div><em>${note}</em>`;
      ul.appendChild(li);
      setTimeout(() => li.querySelector("i").style.width = Math.max(6, f.weight * 100) + "%", 80);
    });
    $("#wizard").scrollIntoView({behavior: "smooth", block: "start"});
  }

  $("#again").onclick = () => {
    $("#result").hidden = true; $("#form").hidden = false; $(".progress").hidden = false; $(".bar").hidden = false;
    $("#gArc").style.strokeDashoffset = 100; $("#needle").style.transform = "rotate(-90deg)";
    $$(".tg").forEach(b => { b.setAttribute("aria-pressed", "false"); state[b.dataset.k] = 0; });
    go(1);
  };

  // reveal on scroll + counters
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
  }), {threshold: .12});
  $$(".reveal").forEach(el => io.observe(el));

  $$("[data-count]").forEach(el => {
    const end = +el.dataset.count, suf = el.dataset.suffix || "", t0 = performance.now();
    const f = t => { const k = Math.min(1, (t - t0) / 1600);
      el.textContent = Math.round(end * (1 - Math.pow(1 - k, 3))).toLocaleString() + suf;
      if (k < 1) requestAnimationFrame(f); };
    requestAnimationFrame(f);
  });
})();
