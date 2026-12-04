// gallery.js - browse annotated clips to find new gold standard / negative examples (admin only)
//
// Three sources:
//   current  the main-task clip pool with the answers saved in this app and the video LLMs' ratings (filtered here)
//   gold     the gold standard clips with every practice answer, to see which are hard (filtered here)
//   model    every clip the old VideoLLaMA model labeled (seeing), with answers from earlier passes (paged by the server)
// The summary panel above the clips shows agreement for both tasks (lib/gallery_stats.js).

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const PAGE_SIZE = 24;

const state = {
    source: 'current', task: 'do', focus: '', relCurrent: 'near', relModel: 'detected', checked: 'all',
    modelActivity: '', agreement: '', interaction: '', minVotes: '0', sortCurrent: 'agreement',
    sortModel: 'random', search: '', hideGold: false, seed: Math.random().toString(36).slice(2, 8),
    vlmCond: 'best', vlmFilter: '', sortGold: 'activity', goldUsed: '', showOld: false,
    batch: ''   // '' = the server's current batch
};
const CONTROLS = {
    focus: '#focus', relCurrent: '#relation-current', relModel: '#relation-model', checked: '#checked',
    modelActivity: '#model-activity', agreement: '#agreement', interaction: '#interaction',
    minVotes: '#min-votes', sortCurrent: '#sort-current', sortModel: '#sort-model', search: '#search',
    vlmCond: '#vlm-cond', vlmFilter: '#vlm-filter', sortGold: '#sort-gold', goldUsed: '#gold-used', batch: '#batch'
};
// &batch=… for the gallery API when a batch other than the current one is picked
const batchQuery = () => (state.batch ? `&batch=${encodeURIComponent(state.batch)}` : '');
const SOURCES = ['current', 'gold', 'model'];
const extra = {};      // per task: /api/admin/gallery/extra (video LLM ratings, interaction from both tasks)
let summaryData = null; // /api/admin/gallery/summary
let data = null;       // last response from /api/admin/gallery
let clips = [];        // clips currently listed (filtered + sorted)
let shown = 0;
let modelActivities = [];
let requestId = 0;

function escapeHTML(value) {
    return String(value ?? '').replace(/[&<>"']/g, c =>
        ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

const pct = (x) => `${Math.round(x * 100)}%`;
const level = (x) => x <= 0.5 ? 'low' : x < 1 ? 'mid' : 'high';
// The tasks this server's coders take, from /api/config
let TASKS = ['do', 'see'];
const taskName = (t) => t.split('_')[0] === 'see' ? 'Seeing' : 'Doing';

function toast(message, isError = false) {
    const el = $('#toast');
    el.textContent = message;
    el.classList.toggle('error', isError);
    el.classList.add('show');
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => el.classList.remove('show'), isError ? 5000 : 2500);
}

function login(message) {
    const modal = $('#login-modal');
    const form = $('#login-form');
    if (message) {
        $('#login-error').textContent = message;
        $('#login-error').hidden = false;
        form.username.value = '';
    }
    modal.hidden = false;
    form.username.focus();
    return new Promise(resolve => {
        form.onsubmit = async (e) => {
            e.preventDefault();
            const res = await fetch('/api/auth/login', {
                method: 'POST',
                credentials: 'include',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ username: form.username.value, password: form.password.value })
            });
            form.password.value = '';
            if (!res.ok) {
                $('#login-error').textContent = (await res.json().catch(() => ({}))).error || 'Login failed.';
                $('#login-error').hidden = false;
                return;
            }
            modal.hidden = true;
            resolve();
        };
    });
}

async function api(path, options = {}) {
    const res = await fetch('/api' + path, {
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        ...options
    });
    if (res.status === 401) {
        await login();
        return api(path, options);
    }
    if (res.status === 403) {
        await fetch('/api/auth/logout', { method: 'POST', credentials: 'include' });
        await login('That account is not an admin. Log in with an admin account.');
        return api(path, options);
    }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `Request failed (${res.status})`);
    return body;
}

// ---------------------------------------------------------------------------
// State <-> URL and controls
// ---------------------------------------------------------------------------

function readURL() {
    const params = new URLSearchParams(location.search);
    for (const key of Object.keys(state)) {
        if (!params.has(key)) continue;
        state[key] = typeof state[key] === 'boolean' ? params.get(key) === 'true' : params.get(key);
    }
    if (!SOURCES.includes(state.source)) state.source = 'current';
    if (!TASKS.includes(state.task)) state.task = TASKS[0];
}

function writeURL() {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(state)) if (value !== '' && value !== false) params.set(key, value);
    history.replaceState(null, '', `${location.pathname}?${params}`);
}

function syncControls() {
    $$('#source button').forEach(b => b.classList.toggle('active', b.dataset.value === state.source));
    $$('#task button').forEach(b => b.classList.toggle('active', b.dataset.value === state.task));
    $$('[data-for]').forEach(el => { el.hidden = !el.dataset.for.split(' ').includes(state.source); });
    $('#hide-gold').checked = state.hideGold;
    $('#show-old').checked = state.showOld;
    const conds = extra[state.task]?.conditions || summaryData?.tasks[state.task]?.models || [];
    if (state.vlmCond !== 'best' && conds.length && !conds.some(c => c.key === state.vlmCond)) state.vlmCond = 'best';
    const best = extra[state.task]?.best || summaryData?.tasks[state.task]?.best;
    $('#vlm-cond').innerHTML = `<option value="best">Best for each task${best ? ` (${escapeHTML(condLabel(state.task, best))})` : ''}</option>` +
        conds.map(c => `<option value="${escapeHTML(c.key)}">${escapeHTML(c.label)}</option>`).join('');
    $('#search').placeholder = state.source === 'model' ? 'Filename…' : 'Filename or coder…';

    const activities = data?.activities[state.task] || [];
    if (state.focus && activities.length && !activities.includes(state.focus)) state.focus = '';
    $('#focus').innerHTML = `<option value="">Any activity</option>` +
        activities.map(a => `<option value="${escapeHTML(a)}">${escapeHTML(a)}</option>`).join('');
    $('#model-activity').innerHTML = `<option value="">Any</option>` +
        modelActivities.map(a => `<option value="${escapeHTML(a)}">${escapeHTML(a)}</option>`).join('');
    for (const [key, sel] of Object.entries(CONTROLS)) $(sel).value = state[key];
    renderSummary();

    $('#source-note').textContent = state.source === 'current'
        ? 'The main-task clips, including ones nobody has annotated yet, with the answers saved in this app and each ' +
          'video LLM\'s top labels for the chosen prompt version (✓ = the coders\' most common answer). Interaction ' +
          'answers are shown separately for the doing and seeing coders.'
        : state.source === 'gold'
        ? `The ${taskName(state.task).toLowerCase()} gold standard clips with every practice answer, graded against the ` +
          'current gold_standards.csv (a label edited after coders answered is graded with the new label).'
        : 'Every clip the old VideoLLaMA model labeled (a seeing-style label, location and description). Clips checked in an earlier pass show those answers: the model validation ' +
          'pass (DD/JY/VM, description accuracy 1–5) and the original doing/seeing pass (confidence 1–3). Older labels ' +
          'count toward every current activity they could mean, e.g. "playing" toward each "playing with…".';
}

// ---------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------

// Current activities a label (possibly from an older label set) could stand for
const mapped = (label) => data.labelMap?.[label] || (data.activities?.[state.task]?.includes(label) ? [label] : []);
const norm = (label) => (label === 'playing without toy' ? 'playing without object' : label);
const shortModel = (m) => m.split(/[0-9.-]/)[0];
const fmt = (x, digits = 2) => (x == null ? '—' : x.toFixed(digits));

// ---------------------------------------------------------------------------
// Video LLM ratings
// ---------------------------------------------------------------------------

function condLabel(task, key) {
    const c = (extra[task]?.conditions || summaryData?.tasks[task]?.models || []).find(c => c.key === key);
    return c ? c.label : key;
}

// The prompt version shown for a task: the chosen one, or the one with the best agreement between models
function condFor(task) {
    const conds = extra[task]?.conditions || summaryData?.tasks[task]?.models || [];
    if (state.vlmCond !== 'best' && conds.some(c => c.key === state.vlmCond)) return state.vlmCond;
    return extra[task]?.best || summaryData?.tasks[task]?.best || conds[0]?.key;
}

function vlmStats(clip, summary) {
    const x = extra[state.task];
    const ratings = x?.ratings[clip.videoFilename];
    const cond = condFor(state.task);
    if (!ratings || !ratings[cond]) return null;
    const merges = x.conditions.find(c => c.key === cond)?.mergesLocomotion;
    const loco = new Set(x.locomotion);
    const merge = (l) => (merges && loco.has(l) ? 'moving around' : l);
    // Coders' most common answer(s), locomotion merged when the prompt version merges it
    const counts = new Map();
    clip.votes.forEach(v => { const l = merge(norm(v.primaryActivity)); counts.set(l, (counts.get(l) || 0) + 1); });
    const topCount = Math.max(0, ...counts.values());
    const majority = new Set([...counts].filter(([, c]) => c === topCount).map(([l]) => l));
    const models = x.models.filter(m => ratings[cond][m]).map(m => {
        const labels = ratings[cond][m];
        const top = labels[0][0];
        return { model: m, labels, top, matchesMajority: majority.has(top),
            coderShare: clip.votes.length ? (counts.get(top) || 0) / clip.votes.length : null };
    });
    const shares = models.map(m => m.coderShare).filter(v => v != null);
    return {
        cond, models, majority,
        distinct: new Set(models.map(m => m.top)).size,
        disagreeWithCoders: clip.votes.length ? models.filter(m => !m.matchesMajority).length : 0,
        coderShare: shares.length ? shares.reduce((a, b) => a + b, 0) / shares.length : null
    };
}

function summarize(votes) {
    const counts = new Map();
    for (const v of votes) counts.set(norm(v.primaryActivity), (counts.get(norm(v.primaryActivity)) || 0) + 1);
    const sorted = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    const withInteraction = votes.filter(v => ['yes', 'no'].includes(v.anyoneInteracting));
    const yes = withInteraction.filter(v => v.anyoneInteracting === 'yes').length;
    return {
        n: votes.length,
        counts: sorted,
        agreement: votes.length ? sorted[0][1] / votes.length : null,
        nInteraction: withInteraction.length,
        yes,
        forFocus: state.focus ? votes.filter(v => mapped(v.primaryActivity).includes(state.focus)).length : 0,
        mentionsFocus: state.focus ? votes.filter(v => [v.primaryActivity, ...(v.otherActivities || [])]
            .some(l => mapped(l).includes(state.focus))).length : 0
    };
}

function matchesCurrent(clip) {
    const s = clip.summary;
    if (s.n < +state.minVotes) return false;
    const v = clip.vlm;
    if (state.vlmFilter === 'rated' && !v) return false;
    if (state.vlmFilter === 'split' && !(v && v.distinct > 1)) return false;
    if (state.vlmFilter === 'agree' && !(v && v.distinct === 1)) return false;
    if (state.vlmFilter === 'vs-coders' && !(v && s.n && v.disagreeWithCoders > v.models.length / 2)) return false;
    if (state.hideGold && clip.gold.some(g => g.modality === state.task)) return false;
    if (state.search) {
        const q = state.search.toLowerCase();
        if (!clip.videoFilename.toLowerCase().includes(q) &&
            !clip.votes.some(v => v.annotatorName.toLowerCase().includes(q))) return false;
    }
    if (state.agreement === 'split' && !(s.n >= 2 && s.agreement < 1)) return false;
    if (state.agreement === 'low' && !(s.n >= 2 && s.agreement <= 0.5)) return false;
    if (state.interaction === 'split' && !(s.yes > 0 && s.yes < s.nInteraction)) return false;
    if (state.interaction === 'yes' && !(s.yes > s.nInteraction / 2)) return false;
    if (state.interaction === 'no' && !(s.nInteraction > 0 && s.yes < s.nInteraction / 2)) return false;
    if (!state.focus) return true;
    switch (state.relCurrent) {
        case 'near': return s.mentionsFocus > 0 && s.forFocus <= s.n / 2;
        case 'mention': return s.mentionsFocus > 0;
        case 'majority': return s.forFocus > s.n / 2;
        case 'model': return !!clip.model && mapped(clip.model.activity).includes(state.focus) && s.forFocus <= s.n / 2;
        default: return true;
    }
}

function sortCurrent(list) {
    const byName = (a, b) => a.videoFilename.localeCompare(b.videoFilename);
    const sorters = {
        agreement: (a, b) => (a.summary.agreement ?? Infinity) - (b.summary.agreement ?? Infinity) ||
            b.summary.n - a.summary.n || byName(a, b),
        focus: (a, b) => b.summary.forFocus - a.summary.forFocus || b.summary.mentionsFocus - a.summary.mentionsFocus || byName(a, b),
        votes: (a, b) => b.summary.n - a.summary.n || byName(a, b),
        models: (a, b) => (a.vlm?.coderShare ?? Infinity) - (b.vlm?.coderShare ?? Infinity) || b.summary.n - a.summary.n || byName(a, b),
        name: byName
    };
    return list.sort(sorters[state.sortCurrent] || sorters.agreement);
}

function matchesGold(clip) {
    if (state.goldUsed === 'on' && clip.disabled) return false;
    if (state.goldUsed === 'off' && !clip.disabled) return false;
    if (state.focus && clip.primaryActivity !== state.focus) return false;
    if (state.search) {
        const q = state.search.toLowerCase();
        if (!clip.videoFilename.toLowerCase().includes(q) && !clip.oldVideoFilename.toLowerCase().includes(q) &&
            !clip.votes.some(v => v.annotatorName.toLowerCase().includes(q))) return false;
    }
    return true;
}

function sortGold(list) {
    const byName = (a, b) => a.videoFilename.localeCompare(b.videoFilename);
    const unanswered = (x) => (x == null ? Infinity : x);
    const sorters = {
        activity: (a, b) => unanswered(a.activityCorrect) - unanswered(b.activityCorrect) || b.votes.length - a.votes.length || byName(a, b),
        interaction: (a, b) => unanswered(a.interactingCorrect) - unanswered(b.interactingCorrect) || b.votes.length - a.votes.length || byName(a, b),
        answers: (a, b) => b.votes.length - a.votes.length || byName(a, b),
        name: byName
    };
    return list.sort(sorters[state.sortGold] || sorters.activity);
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

async function load({ append = false } = {}) {
    const id = ++requestId;
    writeURL();
    if (!append) {
        $$('#grid video').forEach(video => { lazyVideos.unobserve(video); releaseVideo(video); });
        $('#grid').innerHTML = '';
        $('#count').textContent = 'Loading…';
        $('#more').hidden = true;
    }

    if (state.source === 'gold') {
        if (!data || data.source !== 'gold' || data.taskType !== state.task) {
            const result = await api(`/admin/gallery/gold?taskType=${state.task}${batchQuery()}`);
            if (id !== requestId) return;
            data = { ...result, source: 'gold', labelMap: {} };
            data.clips.forEach(c => {
                c.votes = c.answers;
                c.gold = [{ csvRow: c.csvRow, videoFilename: c.videoFilename, type: 'gold', modality: state.task,
                    primaryActivity: c.primaryActivity, negativeOf: '', disabled: c.disabled }];
            });
        }
        syncControls();
        data.clips.forEach(c => { c.summary = summarize(c.votes); });
        clips = sortGold(data.clips.filter(matchesGold));
        shown = 0;
        const answers = data.clips.reduce((n, c) => n + c.votes.length, 0);
        $('#count').textContent = `${clips.length} of ${data.clips.length} gold clips · ${answers} practice answers`;
        showMore();
        return;
    }

    if (state.source === 'current') {
        if (!data || data.source !== 'current' || data.taskType !== state.task || !extra[state.task]) {
            const [result, more] = await Promise.all([
                data?.source === 'current' && data.taskType === state.task ? data : api(`/admin/gallery?source=current&taskType=${state.task}${batchQuery()}`),
                extra[state.task] || api(`/admin/gallery/extra?taskType=${state.task}${batchQuery()}`)]);
            if (id !== requestId) return;
            data = result;
            extra[state.task] = more;
        }
        syncControls();
        data.clips.forEach(c => { c.summary = summarize(c.votes); c.vlm = vlmStats(c, c.summary); });
        clips = sortCurrent(data.clips.filter(matchesCurrent));
        shown = 0;
        const annotated = data.clips.filter(c => c.votes.length).length;
        $('#count').textContent = `${clips.length} of ${data.clips.length} clips · ${annotated} annotated so far`;
        showMore();
        return;
    }

    const params = new URLSearchParams({
        source: 'model', taskType: state.task, focus: state.focus, relation: state.relModel,
        checked: state.checked, modelActivity: state.modelActivity, sort: state.sortModel,
        search: state.search, hideGold: state.hideGold, seed: state.seed,
        offset: append ? clips.length : 0, limit: PAGE_SIZE
    });
    const result = await api(`/admin/gallery?${params}`);
    if (id !== requestId) return;
    modelActivities = result.modelActivities;
    if (append) {
        Object.assign(data.labelMap, result.labelMap);
        data.total = result.total;
    } else {
        data = result;
        clips = [];
        shown = 0;
        syncControls();
    }
    clips.push(...result.clips.map(c => ({ ...c, summary: summarize(c.earlier) })));
    $('#count').textContent = `${data.total.toLocaleString()} clips match · showing ${clips.length.toLocaleString()}`;
    showMore();
    $('#more').hidden = clips.length >= data.total;
}

function showMore() {
    const next = clips.slice(shown, shown + PAGE_SIZE);
    $('#grid').insertAdjacentHTML('beforeend', next.map(cardHTML).join(''));
    next.forEach((clip, i) => bindCard($(`.clip-card[data-i="${shown + i}"]`), clip));
    shown += next.length;
    if (!shown) $('#grid').innerHTML = '<div class="card center"><p>No clips match these filters.</p></div>';
    if (state.source !== 'model') $('#more').hidden = shown >= clips.length;
}

// ---------------------------------------------------------------------------
// Cards
// ---------------------------------------------------------------------------

function voteChips(summary) {
    const top = summary.counts[0]?.[1];
    return summary.counts.map(([label, count]) => {
        const cls = [count === top && summary.n > 1 ? 'top' : '', state.focus && mapped(label).includes(state.focus) ? 'focus' : '']
            .join(' ');
        return `<span class="vote ${cls}">${escapeHTML(label)}<b>×${count}</b></span>`;
    }).join('');
}

function statsHTML(clip) {
    const s = clip.summary;
    const parts = [];
    if (state.source === 'gold') {
        parts.push(s.n ? `<span class="stat">${s.n} practice answer${s.n === 1 ? '' : 's'} · ${clip.coders} coder${clip.coders === 1 ? '' : 's'}</span>`
            : '<span class="stat">No practice answers yet</span>');
        if (s.n) {
            parts.push(`<span class="stat ${level(clip.activityCorrect)}" title="Share of practice answers with the gold activity">Activity right ${pct(clip.activityCorrect)}</span>`);
            parts.push(`<span class="stat ${level(clip.interactingCorrect)}" title="Share of practice answers with the gold interaction answer">Interaction right ${pct(clip.interactingCorrect)}</span>`);
        }
    } else if (state.source === 'current') {
        parts.push(s.n ? `<span class="stat">${s.n} answer${s.n === 1 ? '' : 's'}</span>` : '<span class="stat">Not annotated yet</span>');
        if (s.n >= 2) parts.push(`<span class="stat ${level(s.agreement)}">${pct(s.agreement)} agree</span>`);
    } else if (clip.validationScore == null) {
        parts.push('<span class="stat">Never checked</span>');
    } else {
        parts.push(`<span class="stat ${level(clip.validationScore)}" title="Mean of description accuracy (scaled) and the share of earlier answers that include the model's activity">Validated ${pct(clip.validationScore)}</span>`);
    }
    if (s.nInteraction && state.source === 'model') {
        const split = s.yes > 0 && s.yes < s.nInteraction;
        parts.push(`<span class="stat ${split ? 'mid' : ''}">Interacting: yes ${s.yes}/${s.nInteraction}</span>`);
    }
    clip.gold.forEach((g, i) => {
        // gold/example rows can be switched off (and back on) without losing their type
        const toggle = ['gold', 'example'].includes(g.type.trim().toLowerCase())
            ? `<button type="button" class="chip-toggle" data-gold-toggle="${i}">${g.disabled ? 'use again' : 'stop using'}</button>` : '';
        parts.push(`<span class="stat gold ${g.disabled ? 'off' : ''}" title="gold_standards.csv row ${g.csvRow}${g.disabled ? ' (turned off: not used by the app)' : ''}">★ ${escapeHTML(g.type)}${g.disabled ? ' (off)' : ''} · ${escapeHTML(g.modality)} · ${escapeHTML(g.primaryActivity)}${g.negativeOf ? ` (not ${escapeHTML(g.negativeOf)})` : ''}${toggle}</span>`);
    });
    return parts.join('');
}

function modelHTML(clip) {
    if (!clip.model) return '';
    const answers = state.source === 'model' ? clip.earlier : clip.votes;
    const confirmed = answers.filter(a => [a.primaryActivity, ...(a.otherActivities || [])]
        .some(l => l === clip.model.activity || mapped(l).some(m => mapped(clip.model.activity).includes(m)))).length;
    const check = !answers.length ? '' : confirmed
        ? ` · <span class="confirmed">${confirmed}/${answers.length} coders agree</span>`
        : ` · <span class="unconfirmed">no coder agrees</span>`;
    const focus = state.focus && mapped(clip.model.activity).includes(state.focus) ? ' focus' : '';
    return `
        <div class="model-line">${state.source === 'model' ? 'VideoLLaMA' : 'Old VideoLLaMA (seeing)'}: <span class="vote${focus}">${escapeHTML(clip.model.activity || '—')}</span>
            ${clip.model.location ? `· ${escapeHTML(clip.model.location)}` : ''}${check}</div>
        ${clip.model.description ? `<p class="description" title="Click to show all">${escapeHTML(clip.model.description)}</p>` : ''}`;
}

function goldAnswersTable(clip) {
    if (!clip.votes.length) return '';
    const mark = (ok) => (ok ? '<span class="ok">✓</span>' : '<span class="no">✗</span>');
    const rows = [...clip.votes].sort((a, b) => a.annotatorName.localeCompare(b.annotatorName) || (a.attemptNumber || 0) - (b.attemptNumber || 0))
        .map(a => `
        <tr>
            <td>${escapeHTML(a.annotatorName)}</td>
            <td>${a.attemptNumber ?? ''}</td>
            <td>${mark(a.activityCorrect)} ${escapeHTML(a.primaryActivity)}${a.primaryActivityOther ? `: ${escapeHTML(a.primaryActivityOther)}` : ''}</td>
            <td>${mark(a.interactingCorrect)} ${escapeHTML(a.anyoneInteracting || '')}</td>
        </tr>`).join('');
    return `
        <details><summary>Practice answers (${clip.votes.length})</summary>
            <table class="answers">
                <tr><th>Coder</th><th>Attempt</th><th>Activity</th><th>Interacting</th></tr>
                ${rows}
            </table>
        </details>`;
}

function goldHTML(clip) {
    const reasons = [clip.paReasoning && `<p class="reasoning"><b>Activity:</b> ${escapeHTML(clip.paReasoning)}</p>`,
        clip.aiReasoning && `<p class="reasoning"><b>Interaction:</b> ${escapeHTML(clip.aiReasoning)}</p>`].filter(Boolean).join('');
    return `
        <div class="model-line">Gold: <span class="vote focus">${escapeHTML(clip.primaryActivity)}</span> · interacting: <b>${escapeHTML(clip.anyoneInteracting)}</b></div>
        ${reasons ? `<details><summary>Gold reasoning</summary>${reasons}</details>` : ''}`;
}

function vlmHTML(clip) {
    const v = clip.vlm;
    if (!v) return extra[state.task] ? '<div class="model-line muted">Video LLMs: not rated</div>' : '';
    const rows = v.models.map(m => {
        const [label, p] = m.labels[0];
        const check = !clip.votes.length ? '' : m.matchesMajority ? ' <span class="match" title="The coders\' most common answer">✓</span>'
            : ' <span class="miss" title="Not the coders\' most common answer">✗</span>';
        const focus = state.focus && mapped(label).includes(state.focus) ? ' focus' : '';
        const alts = m.labels.slice(1).map(([l, q]) => `${escapeHTML(l)} ${pct(q)}`).join(', ');
        return `<span class="who">${escapeHTML(shortModel(m.model))}</span>
            <span><span class="vote${focus}">${escapeHTML(label)} <b>${pct(p)}</b></span>${check}${alts ? ` <span class="alt">· ${alts}</span>` : ''}</span>`;
    }).join('');
    return `<div class="vlm" title="Prompt version: ${escapeHTML(condLabel(state.task, v.cond))}">${rows}</div>`;
}

function interactionHTML(clip) {
    const x = extra[state.task]?.interaction[clip.videoFilename] || {};
    const parts = [state.task, ...TASKS.filter(t => t !== state.task)].map(t => {
        const r = x[t];
        if (!r || !r.n) return `<span class="stat">${taskName(t)} coders: —</span>`;
        const split = r.yes > 0 && r.yes < r.n;
        return `<span class="stat ${split ? 'mid' : ''}" title="${taskName(t)} task: coders who said someone is interacting with the child">${taskName(t)} coders: yes ${r.yes}/${r.n}</span>`;
    });
    return `<div class="interaction-line"><span class="muted">Interacting:</span>${parts.join('')}</div>`;
}

function answersTable(answers) {
    if (!answers.length) return '';
    const earlier = state.source === 'model';
    const rows = answers.map(a => `
        <tr>
            ${earlier ? `<td>${a.pass === 'validation' ? 'Validation' : 'Original'}</td>` : ''}
            <td>${escapeHTML(a.annotatorName)}</td>
            <td>${escapeHTML(a.primaryActivity)}${a.primaryActivityOther ? `: ${escapeHTML(a.primaryActivityOther)}` : ''}</td>
            ${earlier ? `<td>${escapeHTML((a.otherActivities || []).join(', '))}</td>
                <td>${a.accuracy != null ? `acc ${a.accuracy}/5` : a.confidence != null ? `conf ${a.confidence}/3` : ''}</td>` : ''}
            <td>${escapeHTML(a.anyoneInteracting || '')}</td>
        </tr>`).join('');
    return `
        <details><summary>${earlier ? 'Earlier answers' : 'Answers'} (${answers.length})</summary>
            <table class="answers">
                <tr>${earlier ? '<th>Pass</th>' : ''}<th>Coder</th><th>Activity</th>${earlier ? '<th>Also</th><th>Rating</th>' : ''}<th>Interacting</th></tr>
                ${rows}
            </table>
        </details>`;
}

function cardHTML(clip, i) {
    const index = shown + i;
    const answers = state.source === 'model' ? clip.earlier : clip.votes;
    const name = clip.videoFilename || clip.key;
    return `
        <div class="clip-card" data-i="${index}">
            <div class="video-frame">
                ${clip.src ? `<video data-src="${escapeHTML(clip.src)}" controls preload="none" playsinline muted></video>` : ''}
                <div class="video-placeholder" ${clip.src ? 'hidden' : ''}><strong>Video not available</strong><span>${escapeHTML(name)}</span></div>
            </div>
            <div class="clip-body">
                <div class="clip-name">${escapeHTML(name)}${clip.oldVideoFilename && clip.oldVideoFilename !== name ? `<br>was ${escapeHTML(clip.oldVideoFilename)}` : ''}</div>
                <div class="clip-stats">${statsHTML(clip)}</div>
                ${clip.summary.n ? `<div class="votes">${voteChips(clip.summary)}</div>` : ''}
                ${state.source === 'gold' ? goldHTML(clip) : ''}
                ${state.source === 'current' ? interactionHTML(clip) + vlmHTML(clip) : ''}
                ${state.source === 'model' || state.showOld ? modelHTML(clip) : ''}
                ${state.source === 'gold' ? goldAnswersTable(clip) : answersTable(answers)}
                ${state.source === 'gold' ? '' : `<div class="add-slot"><button type="button" class="btn btn-small" data-add ${clip.src ? '' : 'disabled'}>＋ Add to gold standards</button></div>`}
            </div>
        </div>`;
}

// Videos load when the card scrolls into view and are released when it scrolls away (unless playing).
// Videos kept loaded tie up the browser's few connections to the server, and later ones never load.
const lazyVideos = new IntersectionObserver(entries => {
    for (const { target: video, isIntersecting } of entries) {
        if (isIntersecting && !video.getAttribute('src')) {
            video.src = video.dataset.src;
            video.preload = 'metadata';
        } else if (!isIntersecting && video.paused && video.getAttribute('src')) {
            releaseVideo(video);
        }
    }
}, { rootMargin: '400px' });

function releaseVideo(video) {
    video.pause();
    video.removeAttribute('src');
    video.load();
}

function bindCard(el, clip) {
    const video = $('video', el);
    if (video) {
        video.addEventListener('error', () => {
            if (!video.getAttribute('src')) return;
            video.hidden = true;
            video.nextElementSibling.hidden = false;
        });
        lazyVideos.observe(video);
    }
    $('[data-add]', el)?.addEventListener('click', () => openAddForm(el, clip));
}

// ---------------------------------------------------------------------------
// Add to gold standards
// ---------------------------------------------------------------------------

function defaultsFor(clip) {
    const answers = state.source === 'model' ? clip.earlier : clip.votes;
    const list = data.activities[state.task];
    const top = clip.summary.counts[0]?.[0];
    const topMapped = top ? mapped(top) : [];
    const s = clip.summary;
    const negativeRelation = state.source === 'model' ? state.relModel === 'model-only'
        : ['near', 'model'].includes(state.relCurrent);
    return {
        primary_activity: topMapped.length === 1 && list.includes(topMapped[0]) ? topMapped[0] : '',
        anyone_interacting: !s.nInteraction ? '' : s.yes > s.nInteraction / 2 ? 'yes' : 'no',
        negative_of: state.focus && negativeRelation && !topMapped.includes(state.focus) ? state.focus : '',
        hasAnswers: answers.length > 0
    };
}

const activityOptions = (list, selected, blank) =>
    `<option value="">${blank}</option>` +
    list.map(a => `<option value="${escapeHTML(a)}" ${a === selected ? 'selected' : ''}>${escapeHTML(a)}</option>`).join('');

function openAddForm(el, clip) {
    const d = defaultsFor(clip);
    const slot = $('.add-slot', el);
    slot.innerHTML = `
        <form class="add-form">
            <label>Task
                <select name="modality">
                    ${TASKS.map(t => `<option value="${t}" ${t === state.task ? 'selected' : ''}>${taskName(t)}</option>`).join('')}
                </select>
            </label>
            <label>Type
                <select name="type">
                    <option value="candidate" selected>candidate (shortlist; not used yet)</option>
                    ${state.source === 'current' ? '' : `<option value="gold">gold (practice pool)</option>
                    <option value="example">example (shown with answers)</option>`}
                    <option value="confusing">confusing</option>
                </select>
            </label>
            <label>Correct activity
                <select name="primary_activity">${activityOptions(data.activities[state.task], d.primary_activity, 'Choose…')}</select>
            </label>
            <label>Anyone interacting
                <select name="anyone_interacting">
                    <option value="">Choose…</option>
                    ${['yes', 'no'].map(v => `<option ${v === d.anyone_interacting ? 'selected' : ''}>${v}</option>`).join('')}
                </select>
            </label>
            <label class="full">Negative example of
                <select name="negative_of">${activityOptions(data.activities[state.task], d.negative_of, '— (not a negative example)')}</select>
            </label>
            <label class="full">Primary activity reasoning
                <textarea name="pa_reasoning" placeholder="Why this is the correct activity${d.negative_of ? ` and not ${escapeHTML(d.negative_of)}` : ''}…"></textarea>
            </label>
            <label class="full">Interaction reasoning
                <textarea name="ai_reasoning"></textarea>
            </label>
            <div class="full hint">
                ${state.source === 'current'
                    ? 'This is a main-task clip, so it can only be a candidate or confusing: as gold or example, coders would see the answer before annotating it.'
                    : 'Gold and example rows change what coders see in training right away, and adding a gold clip reshuffles practice sets for coders still in training. Add as <em>candidate</em> to shortlist it, then change its type in the gold standards editor.'}
            </div>
            <div class="full" style="display: flex; gap: 8px;">
                <button type="submit" class="btn btn-primary btn-small">Add</button>
                <button type="button" class="btn btn-small" data-cancel>Cancel</button>
            </div>
        </form>`;
    const form = $('form', slot);

    form.modality.addEventListener('change', () => {
        const list = data.activities[form.modality.value];
        form.primary_activity.innerHTML = activityOptions(list, form.primary_activity.value, 'Choose…');
        form.negative_of.innerHTML = activityOptions(list, form.negative_of.value, '— (not a negative example)');
    });
    $('[data-cancel]', form).addEventListener('click', () => {
        slot.innerHTML = '<button type="button" class="btn btn-small" data-add>＋ Add to gold standards</button>';
        $('[data-add]', slot).addEventListener('click', () => openAddForm(el, clip));
    });
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (!form.primary_activity.value || !form.anyone_interacting.value) {
            toast('Choose the correct activity and the interaction answer', true);
            return;
        }
        if (form.negative_of.value && form.negative_of.value === form.primary_activity.value) {
            toast('A clip can\'t be a negative example of its own activity', true);
            return;
        }
        const button = $('[type=submit]', form);
        button.disabled = true;
        try {
            const result = await api('/admin/gold', {
                method: 'POST',
                body: JSON.stringify({
                    source: state.source,
                    key: clip.key,
                    video_filename: clip.videoFilename,
                    modality: form.modality.value,
                    type: form.type.value,
                    primary_activity: form.primary_activity.value,
                    anyone_interacting: form.anyone_interacting.value,
                    negative_of: form.negative_of.value,
                    pa_reasoning: form.pa_reasoning.value,
                    ai_reasoning: form.ai_reasoning.value
                })
            });
            clip.gold.push({
                csvRow: result.csvRow, videoFilename: result.videoFilename, type: form.type.value,
                modality: form.modality.value, primaryActivity: form.primary_activity.value,
                negativeOf: form.negative_of.value, disabled: false
            });
            $('.clip-stats', el).innerHTML = statsHTML(clip);
            slot.innerHTML = `<span class="saved-note" style="color: var(--good); font-size: 13px;">✓ Added as row ${result.csvRow} of gold_standards.csv</span>`;
            toast(`Added ${result.videoFilename} as row ${result.csvRow}`);
        } catch (error) {
            toast('Could not add: ' + error.message, true);
            button.disabled = false;
        }
    });
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

function reload() {
    load().catch(err => {
        $('#count').textContent = '';
        $('#grid').innerHTML = `<div class="card center"><p class="error">${escapeHTML(err.message)}</p></div>`;
    });
}

$$('#source button').forEach(b => b.addEventListener('click', () => { state.source = b.dataset.value; syncControls(); reload(); }));
$$('#task button').forEach(b => b.addEventListener('click', () => { state.task = b.dataset.value; reload(); }));
// A new batch drops everything loaded for the old one
$('#batch').addEventListener('change', () => {
    state.batch = $('#batch').value;
    data = null;
    for (const k of Object.keys(extra)) delete extra[k];
    summaryData = null;
    reload();
    loadSummary();
});
for (const [key, sel] of Object.entries(CONTROLS)) {
    if (key === 'search' || key === 'batch') continue;
    $(sel).addEventListener('change', () => { state[key] = $(sel).value; reload(); });
}
let searchTimer;
$('#search').addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { state.search = $('#search').value.trim(); reload(); }, 300);
});
$('#grid').addEventListener('click', async (e) => {
    const description = e.target.closest('.description');
    if (description) description.classList.toggle('open');

    const btn = e.target.closest('[data-gold-toggle]');
    if (!btn) return;
    const el = btn.closest('.clip-card');
    const clip = clips[+el.dataset.i];
    const g = clip.gold[+btn.dataset.goldToggle];
    btn.disabled = true;
    try {
        await api(`/admin/gold/${g.csvRow - 2}`, {
            method: 'POST',
            body: JSON.stringify({ video_filename: g.videoFilename, disabled: g.disabled ? '' : 'yes' })
        });
        g.disabled = !g.disabled;
        $('.clip-stats', el).innerHTML = statsHTML(clip);
        toast(`Row ${g.csvRow} ${g.disabled ? 'is no longer used by the app' : `is used again as ${g.type} for ${taskName(g.modality).toLowerCase()}`}`);
    } catch (error) {
        toast(error.message, true);
        btn.disabled = false;
    }
});
$('#hide-gold').addEventListener('change', () => { state.hideGold = $('#hide-gold').checked; reload(); });
$('#show-old').addEventListener('change', () => { state.showOld = $('#show-old').checked; reload(); });
$('#vlm-cond').addEventListener('change', () => renderSummary());
$('#reshuffle').addEventListener('click', () => { state.seed = Math.random().toString(36).slice(2, 8); reload(); });
$('#more').addEventListener('click', () => {
    if (state.source !== 'model') showMore();
    else load({ append: true }).catch(err => toast(err.message, true));
});

// ---------------------------------------------------------------------------
// Summary panel: both tasks
// ---------------------------------------------------------------------------

function renderSummary() {
    const el = $('#summary');
    if (!summaryData) return;
    el.innerHTML = TASKS.map(t => summaryTaskHTML(t, summaryData.tasks[t])).join('');
    $$('[data-goto-gold]', el).forEach(a => a.addEventListener('click', (e) => {
        e.preventDefault();
        Object.assign(state, { source: 'gold', task: a.dataset.task, search: a.dataset.gotoGold, focus: '' });
        $('#search').value = state.search;
        syncControls();
        reload();
    }));
}

function summaryTaskHTML(t, s) {
    const c = s.coders, g = s.gold;
    const cond = condFor(t);
    const sel = s.models.find(m => m.key === cond);
    const models = summaryData.vlm?.models || [];
    const row = (label, value, note = '') => `<tr><td>${label}${note ? `<div class="note">${note}</div>` : ''}</td><td class="num">${value}</td></tr>`;
    const coders = `
        <h4>Coders</h4>
        <table class="kv">
            ${row('Krippendorff\'s α, activity', fmt(c.activityAlpha))}
            ${row('Two coders give the same activity', c.activityAgreement == null ? '—' : pct(c.activityAgreement))}
            ${row('Krippendorff\'s α, anyone interacting', fmt(c.interactingAlpha), `${taskName(t)} task only · ${c.interactingYes == null ? '—' : pct(c.interactingYes)} of answers say yes`)}
            ${row('Two coders give the same interaction answer', c.interactingAgreement == null ? '—' : pct(c.interactingAgreement))}
        </table>
        <p class="note">${c.coders} coders · ${c.answers} answers · ${c.clipsWith2} clips with 2+ answers (α and agreement use these)</p>`;
    const vlm = !sel ? '<h4>Video LLMs</h4><p class="note">No model ratings on this server (data/vlm_ratings.json).</p>' : `
        <h4>Video LLMs · ${escapeHTML(sel.label)}</h4>
        <table class="kv">
            ${row('Krippendorff\'s α between all three models', fmt(sel.alphaAll))}
            ${row('α between qwen and internvl', fmt(sel.alphaQwenInternvl))}
            ${models.map(m => row(`${escapeHTML(shortModel(m))} matches a coder`, sel.withCoders[m] == null ? '—' : pct(sel.withCoders[m]))).join('')}
            ${row('Coder matches another coder, moving merged', c.activityAgreementMerged == null ? '—' : pct(c.activityAgreementMerged), 'reference for the rows above; higher than “two coders give the same activity” because walking, crawling and being moved count as one')}
        </table>
        <p class="note">α between models: ${sel.scoredClips} scored clips. Matches: each model's top label against every coder answer on the ${sel.ratedClips} rated clips, walking/crawling/being moved merged into “moving around”. The models only label the activity, not interaction.</p>
        <details><summary>All prompt versions</summary>
            <div class="table-scroll"><table class="kv">
                <tr><th>Prompt version</th><th class="num">α all</th><th class="num">α q+i</th>${models.map(m => `<th class="num">${escapeHTML(shortModel(m))}</th>`).join('')}</tr>
                ${s.models.map(m => `<tr class="${m.key === cond ? 'sel' : ''}"><td>${escapeHTML(m.label)}${m.key === s.best ? ' ★' : ''}</td>
                    <td class="num">${fmt(m.alphaAll)}</td><td class="num">${fmt(m.alphaQwenInternvl)}</td>
                    ${models.map(x => `<td class="num">${m.withCoders[x] == null ? '—' : pct(m.withCoders[x])}</td>`).join('')}</tr>`).join('')}
            </table></div>
            <p class="note">★ highest α between models. Model columns: share of coder answers matching the model.</p>
        </details>`;
    const gold = `
        <h4>Gold standard difficulty</h4>
        <table class="kv">
            ${row('Practice answers with the gold activity', g.activityCorrect == null ? '—' : pct(g.activityCorrect))}
            ${row('Practice answers with the gold interaction answer', g.interactingCorrect == null ? '—' : pct(g.interactingCorrect))}
        </table>
        <p class="note">${g.answers} practice answers from ${g.coders} coders on ${g.clipsAnswered} of ${g.clips} gold clips. Hardest:</p>
        <ol class="hard-list">${g.hardest.map(h => `<li><a href="#" data-goto-gold="${escapeHTML(h.videoFilename)}" data-task="${t}">${escapeHTML(h.primaryActivity)}</a>
            · activity ${pct(h.activityCorrect)}, interaction ${pct(h.interactingCorrect)} right (${h.answers})${h.disabled ? ' · off' : ''}</li>`).join('')}</ol>`;
    return `<section class="summary-task ${t === state.task ? 'current' : ''}"><h3>${taskName(t)}</h3>${coders}${vlm}${gold}</section>`;
}

async function loadSummary() {
    try {
        summaryData = await api(`/admin/gallery/summary${state.batch ? `?batch=${encodeURIComponent(state.batch)}` : ''}`);
        syncControls();
        renderSummary();
    } catch (err) {
        $('#summary').innerHTML = `<p class="error">Could not load the summary: ${escapeHTML(err.message)}</p>`;
    }
}

(async () => {
    try {
        const c = await (await fetch('/api/config', { credentials: 'include' })).json();
        if (Array.isArray(c.coderTaskTypes) && c.coderTaskTypes.length) TASKS = c.coderTaskTypes;
    } catch (e) { /* keep do/see */ }
    // The Doing/Seeing buttons stand for this server's tasks
    $$('#task button').forEach(b => { b.dataset.value = TASKS.find(t => taskName(t) === b.textContent.trim()) || b.dataset.value; });
    // Batches: the current one first (value ''), then the others, newest name first
    try {
        const { current, batches } = await api('/admin/batches');
        const n = (o) => Object.entries(o).map(([t, k]) => `${k} ${taskName(t).toLowerCase()}`).join(', ') || 'no answers yet';
        const others = batches.filter(b => !b.current).sort((a, b) => b.batch.localeCompare(a.batch));
        $('#batch').innerHTML = `<option value="">${escapeHTML(current)} (current) · ${escapeHTML(n(batches.find(b => b.current)?.main || {}))}</option>` +
            others.map(b => `<option value="${escapeHTML(b.batch)}">${escapeHTML(b.batch)} · ${escapeHTML(n(b.main))}</option>`).join('');
    } catch (e) {
        $('#batch').innerHTML = '<option value="">Current batch</option>';
    }
    readURL();
    if (state.batch && ![...$('#batch').options].some(o => o.value === state.batch)) state.batch = '';
    syncControls();
    reload();
    loadSummary();
})();
