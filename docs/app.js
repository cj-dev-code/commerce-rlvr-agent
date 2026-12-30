(function () {
  const D = window.RLVR_DATA;
  if (!D) return;

  let activeCat = 'all';
  let diffMode = 'ood';

  const lbBody = document.getElementById('leaderboard-body');
  const selBase = document.getElementById('sel-base');
  const selCand = document.getElementById('sel-cand');
  const selFilter = document.getElementById('sel-filter');
  const diffSummary = document.getElementById('diff-summary');
  const tau2Summary = document.getElementById('tau2-summary');
  const oodControls = document.getElementById('ood-controls');
  const diffHead = document.getElementById('diff-head');
  const diffBody = document.getElementById('diff-body');
  const passkBody = document.getElementById('passk-body');

  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function renderLeaderboard() {
    const rows = D.arms.map((a) => {
      let passed = a.passed;
      let total = a.total;
      let rate = a.pass_rate;
      if (activeCat !== 'all') {
        const c = a.by_category[activeCat];
        passed = c.passed;
        total = c.total;
        rate = c.rate;
      }
      return { arm: a.arm, note: a.note, passed, total, rate, ci: a.wilson_95, p50: a.p50_gen_s };
    }).sort((x, y) => y.rate - x.rate || x.p50 - y.p50);

    lbBody.innerHTML = rows.map((r) => {
      const pct = (r.rate * 100).toFixed(1);
      const isOurs = r.arm === 'mt_grpo_v2_qwen3_4b';
      const isBad = r.rate < 0.45;
      const ciStr = activeCat === 'all' ? `[${r.ci[0].toFixed(3)}, ${r.ci[1].toFixed(3)}]` : '—';
      return `<tr class="${isOurs ? 'highlight' : ''}">
        <td><span class="arm-name">${esc(r.arm)}</span><span class="arm-note">${esc(r.note)}</span></td>
        <td class="mono">${r.passed}/${r.total}</td>
        <td class="mono"><span class="bar-track"><span class="bar-fill ${isBad ? 'bad' : ''}" style="width:${pct}%"></span></span>${pct}%</td>
        <td class="mono">${ciStr}</td>
        <td class="mono">${r.p50.toFixed(3)}s</td>
      </tr>`;
    }).join('');
  }

  function renderDiff() {
    if (diffMode === 'tau2') {
      oodControls.style.display = 'none';
      tau2Summary.style.display = 'block';
      const bTasks = D.tau2.base.tasks;
      const cTasks = D.tau2.v2.tasks;
      let bOnly = 0, aOnly = 0;
      const rows = bTasks.map((bt, i) => {
        const ct = cTasks[i];
        if (!bt.passed && ct.passed) bOnly++;
        if (bt.passed && !ct.passed) aOnly++;
        const delta = !bt.passed && ct.passed ? 'WIN (+1)' : (bt.passed && !ct.passed ? 'REGRESS (-1)' : 'SAME');
        const cls = delta.startsWith('WIN') ? 'badge-pass' : (delta.startsWith('REGRESS') ? 'badge-fail' : 'badge-neutral');
        return `<tr>
          <td class="mono">Task #${esc(bt.task_id)}</td>
          <td><span class="badge ${bt.passed ? 'badge-pass' : 'badge-fail'}">${bt.passed ? 'PASS' : 'FAIL'}</span></td>
          <td><span class="badge ${ct.passed ? 'badge-pass' : 'badge-fail'}">${ct.passed ? 'PASS' : 'FAIL'}</span></td>
          <td><span class="badge ${cls}">${delta}</span></td>
        </tr>`;
      });
      tau2Summary.textContent = `tau2_base_qwen3_4b: ${D.tau2.base.passed}/${D.tau2.base.n_tasks} (15.0%) -> tau2_mt_grpo_v2: ${D.tau2.v2.passed}/${D.tau2.v2.n_tasks} (35.0%) | b_only=${bOnly}, a_only=${aOnly}`;
      diffHead.innerHTML = '<tr><th>tau2-bench Retail Task</th><th>Base (3/20)</th><th>MT-GRPO v2 (7/20)</th><th>Delta</th></tr>';
      diffBody.innerHTML = rows.join('');
      return;
    }

    oodControls.style.display = 'flex';
    tau2Summary.style.display = 'none';
    const baseArm = D.arms.find((a) => a.arm === selBase.value) || D.arms[D.arms.length - 1];
    const candArm = D.arms.find((a) => a.arm === selCand.value) || D.arms[0];
    const filter = selFilter.value;

    let wins = 0, regs = 0;
    const rows = [];
    for (let i = 0; i < baseArm.tasks.length; i++) {
      const bt = baseArm.tasks[i];
      const ct = candArm.tasks[i];
      if (!bt.passed && ct.passed) wins++;
      if (bt.passed && !ct.passed) regs++;
      if (filter === 'flips' && bt.passed === ct.passed) continue;
      if (filter === 'cand_fail' && ct.passed) continue;
      const delta = !bt.passed && ct.passed ? 'WIN' : (bt.passed && !ct.passed ? 'REGRESS' : 'SAME');
      const cls = delta === 'WIN' ? 'badge-pass' : (delta === 'REGRESS' ? 'badge-fail' : 'badge-neutral');
      rows.push(`<tr>
        <td class="mono">${esc(ct.task_id)}</td>
        <td class="mono">${esc(ct.category)}</td>
        <td><span class="badge ${bt.passed ? 'badge-pass' : 'badge-fail'}">${bt.passed ? 'PASS' : 'FAIL'}</span></td>
        <td><span class="badge ${ct.passed ? 'badge-pass' : 'badge-fail'}">${ct.passed ? 'PASS' : 'FAIL'}</span></td>
        <td><span class="badge ${cls}">${delta}</span></td>
        <td class="mono">${ct.turns}t &middot; ${ct.gen_s}s</td>
      </tr>`);
    }
    diffSummary.textContent = `Wins: +${wins} | Regressions: -${regs} | Showing ${rows.length} rows`;
    diffHead.innerHTML = '<tr><th>Task ID</th><th>Category</th><th>Baseline</th><th>Candidate</th><th>Delta</th><th>Turns / Time</th></tr>';
    diffBody.innerHTML = rows.length ? rows.join('') : '<tr><td colspan="6" class="mono">No matching tasks for this filter.</td></tr>';
  }

  function renderPassk() {
    passkBody.innerHTML = D.passk.map((p) => {
      const isOurs = p.arm === 'mt_grpo_v2_qwen3_4b';
      return `<tr class="${isOurs ? 'highlight' : ''}">
        <td class="arm-name">${esc(p.arm)}</td>
        <td class="mono">${p.pass_hat['1'].toFixed(4)}</td>
        <td class="mono">${p.pass_hat['2'].toFixed(4)}</td>
        <td class="mono">${p.pass_hat['3'].toFixed(4)}</td>
        <td class="mono"><strong>${p.pass_hat['4'].toFixed(4)}</strong></td>
      </tr>`;
    }).join('');
  }

  D.arms.forEach((a) => {
    selBase.add(new Option(`${a.arm} (${a.passed}/60)`, a.arm));
    selCand.add(new Option(`${a.arm} (${a.passed}/60)`, a.arm));
  });
  selBase.value = 'jarrodbarnes_qwen3_4b_grpo';
  selCand.value = 'mt_grpo_v2_qwen3_4b';

  document.getElementById('cat-tabs').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-cat]');
    if (!btn) return;
    activeCat = btn.dataset.cat;
    document.querySelectorAll('#cat-tabs .tab').forEach((b) => b.classList.toggle('active', b === btn));
    renderLeaderboard();
  });

  document.getElementById('diff-mode-tabs').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-mode]');
    if (!btn) return;
    diffMode = btn.dataset.mode;
    document.querySelectorAll('#diff-mode-tabs .tab').forEach((b) => b.classList.toggle('active', b === btn));
    renderDiff();
  });

  [selBase, selCand, selFilter].forEach((el) => el.addEventListener('change', renderDiff));

  renderLeaderboard();
  renderDiff();
  renderPassk();
})();
