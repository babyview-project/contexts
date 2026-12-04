// admin.js - training status per annotator ID and rating coverage per task

const $ = (sel) => document.querySelector(sel);
let data = null;

function escapeHTML(value) {
    return String(value ?? '').replace(/[&<>"']/g, c =>
        ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

const pct = (x) => x == null ? '–' : `${Math.round(x * 100)}%`;

function login() {
    const modal = $('#login-modal');
    const form = $('#login-form');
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
                $('#login-error').textContent = (await res.json().catch(() => ({}))).error || 'Login failed. Please try again.';
                $('#login-error').hidden = false;
                return;
            }
            modal.hidden = true;
            resolve();
        };
    });
}

// The version (batch) shown: '' = the current one; kept in the URL as ?batch=
let batch = new URLSearchParams(location.search).get('batch') || '';
const withBatch = (url) => batch ? `${url}${url.includes('?') ? '&' : '?'}batch=${encodeURIComponent(batch)}` : url;

async function loadBatches() {
    const res = await fetch('/api/admin/batches', { credentials: 'include' });
    if (!res.ok) return;
    const { current, batches } = await res.json();
    const name = (t) => t.split('_')[0] === 'do' ? 'doing' : 'seeing';
    const n = (o) => Object.entries(o).map(([t, k]) => `${k} ${name(t)}`).join(', ') || 'no answers yet';
    const others = batches.filter(b => !b.current).sort((a, b) => b.batch.localeCompare(a.batch));
    $('#batch').innerHTML = `<option value="">${escapeHTML(current)} (current) · ${escapeHTML(n(batches.find(b => b.current)?.main || {}))}</option>` +
        others.map(b => `<option value="${escapeHTML(b.batch)}">${escapeHTML(b.batch)} · ${escapeHTML(n(b.main))}</option>`).join('');
    if (batch && !others.some(b => b.batch === batch)) batch = '';
    $('#batch').value = batch;
}

function syncLinks() {
    document.querySelectorAll('[data-export]').forEach(a => {
        a.dataset.base ||= a.getAttribute('href');
        a.href = withBatch(a.dataset.base);
    });
    $('#gallery-link').href = withBatch('gallery.html');
    history.replaceState(null, '', batch ? `?batch=${encodeURIComponent(batch)}` : location.pathname);
}

async function load() {
    const res = await fetch(withBatch('/api/admin/status'), { credentials: 'include' });
    if (res.status === 401) {
        await login();
        return load();
    }
    // Logged in with a coder (non-admin) account
    if (res.status === 403) {
        await fetch('/api/auth/logout', { method: 'POST', credentials: 'include' });
        $('#login-form').username.value = '';
        $('#login-error').textContent = 'That account is not an admin. Log in with an admin account.';
        $('#login-error').hidden = false;
        await login();
        return load();
    }
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || res.statusText);
    data = await res.json();
    if (!$('#batch').dataset.loaded) {
        $('#batch').dataset.loaded = '1';
        const asked = batch;
        await loadBatches();
        if (batch !== asked) return load();  // the version in the URL doesn't exist: show the current one
    }
    syncLinks();
    render();
    $('#updated').textContent = 'Updated ' + new Date().toLocaleTimeString();
}

function trainingCell(t) {
    if (t.passed) return `<span class="status-pill done">✓ Passed</span> <span class="muted">(${t.attemptsUsed} attempt${t.attemptsUsed === 1 ? '' : 's'})</span>`;
    if (t.attemptsUsed === 0) return '<span class="muted">Not started</span>';
    if (t.attemptsRemaining === 0) return `<span class="status-pill" style="background: var(--bad-bg); color: var(--bad);">✗ Failed</span> <span class="muted">(${t.attemptsUsed}/${t.maxAttempts})</span>`;
    return `<span class="status-pill todo">In progress</span> <span class="muted">(${t.attemptsUsed}/${t.maxAttempts})</span>`;
}

function render() {
    const { coverage, coders, goldStandardWarnings, config } = data;

    $('#warnings').innerHTML = goldStandardWarnings.length ? `
        <div class="warning-box">
            <strong>${goldStandardWarnings.length} gold standard row(s) skipped</strong> · <a href="gold.html">review and fix them →</a>
            <ul>${goldStandardWarnings.map(w => `<li>${escapeHTML(w)}</li>`).join('')}</ul>
        </div>` : '';

    const perCoder = config.assignment.videosPerCoder
        ? `${config.assignment.videosPerCoder} clips per coder`
        : 'every coder gets all clips';
    // The tasks this server's coders take
    const tasks = config.coderTaskTypes || ['do', 'see'];
    const taskName = (t) => t.split('_')[0] === 'do' ? 'Doing' : 'Seeing';
    const old = config.batch !== config.currentBatch;
    $('#coverage').innerHTML = `<p class="muted">Showing version <strong>${escapeHTML(config.batch)}</strong>${old
        ? ` (an earlier version: coders now work on <strong>${escapeHTML(config.currentBatch)}</strong>; the clip pool is the clips annotated in it)`
        : ' (current)'} · the exports below and the Gallery link use this version</p>` + tasks.map(taskType => {
        const c = coverage[taskType];
        const histogram = Object.entries(c.clipsByRatingCount)
            .sort((a, b) => a[0] - b[0])
            .map(([n, clips]) => `${clips} clip${clips === 1 ? '' : 's'} with ${n} rating${n === '1' ? '' : 's'}`)
            .join(' · ');
        return `
            <h3>${taskName(taskType)}</h3>
            <div class="stat-grid">
                <div class="stat"><div class="value">${c.clips}</div><div class="label">clips in pool</div></div>
                <div class="stat"><div class="value">${c.completedRatings} / ${c.targetRatings}</div><div class="label">ratings done (target ${c.ratingsPerClip}/clip)</div></div>
                <div class="stat"><div class="value">${c.clipsFullyRated}</div><div class="label">clips with ${c.ratingsPerClip}+ ratings</div></div>
                <div class="stat"><div class="value">${c.assignedSlots}</div><div class="label">clip slots assigned (${perCoder})</div></div>
            </div>
            <p class="muted" style="font-size: 13px;">${histogram || 'No clips in pool'}</p>`;
    }).join('');

    const filter = $('#filter').value.trim().toLowerCase();
    const rows = coders.filter(c => c.name.toLowerCase().includes(filter));
    $('#coders').innerHTML = rows.length ? rows.map(c => `
        <tr>
            <td><strong>${escapeHTML(c.name)}</strong></td>
            ${tasks.map(t => `
                <td>${trainingCell(c[t].training)}</td>
                <td class="num">${pct(c[t].training.bestScore)}</td>
                <td class="num">${c[t].assigned ? `${c[t].completed} / ${c[t].assigned}` : '–'}</td>
                <td class="num">${checksCell(c[t].attentionChecks)}</td>`).join('')}
        </tr>`).join('') : '<tr><td colspan="9" class="muted">No coders yet</td></tr>';
}

// Passed / answered, in red when any answered check was missed
function checksCell(checks) {
    if (!checks?.answered) return '–';
    const missed = checks.passed < checks.answered;
    return `<span ${missed ? 'class="error" title="Missed an attention check"' : ''}>${checks.passed} / ${checks.answered} passed</span>`;
}

$('#refresh-btn').addEventListener('click', () => load().catch(err => alert(err.message)));
$('#filter').addEventListener('input', () => data && render());
$('#batch').addEventListener('change', () => {
    batch = $('#batch').value;
    $('#coverage').innerHTML = '<p class="muted">Loading…</p>';
    load().catch(err => alert(err.message));
});
load().catch(err => {
    $('#app').innerHTML = `<div class="card center"><h2>Could not load status</h2><p class="error">${escapeHTML(err.message)}</p></div>`;
});
