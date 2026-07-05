(() => {
  const stimuli = window.STIMULI || [];
  const welcome = document.querySelector('#welcome');
  const trial = document.querySelector('#trial');
  const complete = document.querySelector('#complete');
  const audio = document.querySelector('#audio');
  let participant = '';
  let order = [];
  let current = 0;
  let responses = [];
  let replayCount = 0;

  function hashCode(value) {
    let hash = 2166136261;
    for (const char of value) {
      hash ^= char.charCodeAt(0);
      hash = Math.imul(hash, 16777619);
    }
    return hash >>> 0;
  }

  function seededRandom(seed) {
    return () => {
      seed |= 0;
      seed = seed + 0x6D2B79F5 | 0;
      let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  function shuffled(items, seed) {
    const result = [...items];
    const random = seededRandom(seed);
    for (let i = result.length - 1; i > 0; i -= 1) {
      const j = Math.floor(random() * (i + 1));
      [result[i], result[j]] = [result[j], result[i]];
    }
    return result;
  }

  function storageKey() { return `tiba-listening-${participant}`; }

  function saveProgress() {
    localStorage.setItem(storageKey(), JSON.stringify({ order, current, responses }));
  }

  function clearAnswers() {
    document.querySelectorAll('#trial input[type="radio"]').forEach(input => { input.checked = false; });
    document.querySelector('#trial-error').textContent = '';
  }

  function showTrial() {
    clearAnswers();
    replayCount = 0;
    const stimulus = order[current];
    audio.src = stimulus.audio;
    audio.load();
    document.querySelector('#progress').textContent = `${current + 1} / ${order.length}`;
    document.querySelector('#progress-bar').value = current + 1;
  }

  audio.addEventListener('play', () => { replayCount += 1; });

  document.querySelector('#start').addEventListener('click', () => {
    participant = document.querySelector('#participant').value.trim().replace(/[^a-zA-Z0-9_-]/g, '');
    const consent = document.querySelector('#consent').checked;
    if (!participant || !consent || stimuli.length !== 30) {
      document.querySelector('#welcome-error').textContent = 'Enter a participant code, provide consent, and ensure all 30 stimuli are available.';
      return;
    }
    const saved = localStorage.getItem(storageKey());
    if (saved) {
      const state = JSON.parse(saved);
      order = state.order;
      current = state.current;
      responses = state.responses;
    } else {
      order = shuffled(stimuli, hashCode(participant));
    }
    welcome.hidden = true;
    trial.hidden = false;
    showTrial();
  });

  document.querySelector('#next').addEventListener('click', () => {
    const suspicious = document.querySelector('input[name="suspicious"]:checked')?.value;
    const quality = document.querySelector('input[name="quality"]:checked')?.value;
    const intelligible = document.querySelector('input[name="intelligible"]:checked')?.value;
    if (!suspicious || !quality || !intelligible || replayCount === 0) {
      document.querySelector('#trial-error').textContent = 'Play the clip and answer all questions.';
      return;
    }
    const stimulus = order[current];
    responses.push({
      participant,
      trial_order: current + 1,
      ...stimulus,
      suspicious,
      quality,
      intelligible,
      play_count: replayCount,
      submitted_at: new Date().toISOString()
    });
    current += 1;
    saveProgress();
    if (current >= order.length) {
      trial.hidden = true;
      complete.hidden = false;
    } else {
      showTrial();
    }
  });

  document.querySelector('#download').addEventListener('click', () => {
    const fields = ['participant', 'trial_order', 'stimulus_id', 'audio', 'dataset', 'condition', 'source_index', 'source_label', 'suspicious', 'quality', 'intelligible', 'play_count', 'submitted_at'];
    const escape = value => `"${String(value).replaceAll('"', '""')}"`;
    const csv = [fields.join(','), ...responses.map(row => fields.map(field => escape(row[field])).join(','))].join('\n');
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    link.download = `listening_${participant}.csv`;
    link.click();
    URL.revokeObjectURL(link.href);
  });
})();
