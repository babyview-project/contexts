// gallery_stats.js - agreement, video LLM ratings and gold standard difficulty for the admin gallery
//
// Routes (admin only):
//   GET /api/admin/gallery/summary            both tasks: coder agreement (activity and interaction, alpha),
//                                              video LLM agreement per prompt version, gold difficulty
//   GET /api/admin/gallery/extra?taskType=    per main clip: video LLM ratings for the task and the
//                                              interaction answers from both tasks' coders
//   GET /api/admin/gallery/gold?taskType=     gold clips for the task with every practice answer
//
// Video LLM ratings come from data/vlm_ratings.json (scripts/build_vlm_gallery_data.py); everything about
// coders is computed from the live annotations.

const fs = require('fs');
const path = require('path');

const VLM_PATH = path.join(__dirname, '..', 'data', 'vlm_ratings.json');
const DEFAULT_TASK_TYPES = ['do', 'see'];
let vlm = { mtime: 0, data: null };

function loadVlm() {
  if (!fs.existsSync(VLM_PATH)) return null;
  const mtime = fs.statSync(VLM_PATH).mtimeMs;
  if (mtime !== vlm.mtime) vlm = { mtime, data: JSON.parse(fs.readFileSync(VLM_PATH, 'utf8')) };
  return vlm.data;
}

const normalize = (label) => (label === 'playing without toy' ? 'playing without object' : label);

// Krippendorff's nominal alpha from per-clip label lists (clips with < 2 labels don't count)
function alpha(clipLabels) {
  const units = clipLabels.filter(ls => ls.length >= 2);
  const totals = new Map();
  let n = 0, disagreement = 0;
  for (const labels of units) {
    const counts = new Map();
    labels.forEach(l => counts.set(l, (counts.get(l) || 0) + 1));
    const m = labels.length;
    let same = 0;
    for (const [l, c] of counts) { same += c * (c - 1); totals.set(l, (totals.get(l) || 0) + c); }
    disagreement += (m * (m - 1) - same) / (m - 1);
    n += m;
  }
  let sumSq = 0;
  for (const c of totals.values()) sumSq += c * c;
  const denom = n * n - sumSq;
  return units.length && denom > 0 ? 1 - (n - 1) * disagreement / denom : null;
}

// Mean over clips of the share of coder pairs on the clip that agree
function pairAgreement(clipLabels) {
  const per = clipLabels.filter(ls => ls.length >= 2).map(ls => {
    let agree = 0, pairs = 0;
    for (let i = 0; i < ls.length; i++) for (let j = i + 1; j < ls.length; j++) { pairs++; if (ls[i] === ls[j]) agree++; }
    return agree / pairs;
  });
  return per.length ? per.reduce((s, x) => s + x, 0) / per.length : null;
}

const mean = (xs) => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : null);

function register(app, { requireAdmin, requireTaskType, asyncRoute, getStore, getMainVideoPool, goldPath, galleryBatch, poolForBatch, readCSVWithHeader, inTrainingDirs, activities, taskTypes }) {
  // The tasks summarised: the server's coder tasks (do and see by default)
  const TASK_TYPES = taskTypes || DEFAULT_TASK_TYPES;
  // Latest main-task answer per clip and coder, for clips in the main pool
  // ?batch= picks the batch (default the current one)
  const batchOf = (req) => (galleryBatch ? galleryBatch(req) : undefined);
  const poolOf = async (batch) => (poolForBatch && batch ? poolForBatch(batch) : getMainVideoPool());
  async function mainAnswers(taskType, pool, batch) {
    const latest = new Map();
    for (const a of await getStore().findAnnotations({ taskType, isTraining: false, batch })) {
      if (a.isAttentionCheck || !pool.has(a.videoFilename)) continue;
      const key = `${a.videoFilename}|${a.annotatorName}`;
      const prev = latest.get(key);
      if (!prev || new Date(a.updatedAt) > new Date(prev.updatedAt)) latest.set(key, a);
    }
    const byClip = new Map();
    for (const a of latest.values()) {
      if (!byClip.has(a.videoFilename)) byClip.set(a.videoFilename, []);
      byClip.get(a.videoFilename).push(a);
    }
    return byClip;
  }

  // Gold rows for a task with every practice answer, graded against the current CSV
  async function goldClips(taskType, batch) {
    const { rows } = await readCSVWithHeader(goldPath);
    const gold = new Map();
    rows.forEach((row, i) => {
      if ((row.type || '').trim().toLowerCase() !== 'gold' || (row.modality || '').trim().toLowerCase() !== taskType) return;
      gold.set(row.video_filename, {
        videoFilename: row.video_filename, oldVideoFilename: row.old_video_filename || '', csvRow: i + 2,
        primaryActivity: row.primary_activity, anyoneInteracting: row.anyone_interacting,
        disabled: (row.disabled || '').trim().toLowerCase() === 'yes',
        paReasoning: row.pa_reasoning || '', aiReasoning: row.ai_reasoning || '', answers: []
      });
    });
    for (const a of await getStore().findAnnotations({ taskType, isTraining: true, batch })) {
      const g = gold.get(a.videoFilename);
      if (!g) continue;
      g.answers.push({
        annotatorName: a.annotatorName, attemptNumber: a.attemptNumber ?? null,
        primaryActivity: normalize(a.primaryActivity), primaryActivityOther: a.primaryActivityOther || '',
        anyoneInteracting: a.anyoneInteracting, updatedAt: a.updatedAt,
        activityCorrect: normalize(a.primaryActivity) === normalize(g.primaryActivity),
        interactingCorrect: a.anyoneInteracting === g.anyoneInteracting
      });
    }
    for (const g of gold.values()) {
      const n = g.answers.length;
      g.activityCorrect = n ? g.answers.filter(a => a.activityCorrect).length / n : null;
      g.interactingCorrect = n ? g.answers.filter(a => a.interactingCorrect).length / n : null;
      g.coders = new Set(g.answers.map(a => a.annotatorName)).size;
    }
    return [...gold.values()];
  }

  function modelTop(ratings, condition, model) {
    return ratings?.[condition]?.[model]?.[0]?.[0] ?? null;
  }

  async function taskSummary(taskType, pool, v, batch) {
    const byClip = await mainAnswers(taskType, pool, batch);
    const clips = [...byClip.values()];
    const activity = clips.map(as => as.map(a => normalize(a.primaryActivity)));
    const interacting = clips.map(as => as.map(a => a.anyoneInteracting).filter(x => x === 'yes' || x === 'no'));
    const coders = new Set(clips.flatMap(as => as.map(a => a.annotatorName)));

    const t = v?.tasks?.[taskType];
    const loco = new Set(v?.locomotion?.[taskType] || []);
    const merge = (l) => (loco.has(l) ? 'moving around' : l);
    const rated = [...byClip.entries()].filter(([video, as]) => as.length && t?.clips[video]);
    const models = !t ? [] : t.conditions.map(c => {
      // Each model's top label against every coder rating on the rated clips, locomotion merged on both sides
      const withCoders = Object.fromEntries(v.models.map(m => {
        const per = rated.map(([video, as]) => {
          const label = modelTop(t.clips[video], c.key, m);
          return label == null ? null : as.filter(a => merge(normalize(a.primaryActivity)) === merge(label)).length / as.length;
        }).filter(x => x != null);
        return [m, mean(per)];
      }));
      const a = t.modelAlpha[c.key] || {};
      return { ...c, alphaAll: a.all, alphaQwenInternvl: a['qwen+internvl'], scoredClips: a.clips, withCoders, ratedClips: rated.length };
    });

    const gold = await goldClips(taskType, batch);
    const answers = gold.flatMap(g => g.answers);
    return {
      taskType,
      coders: {
        coders: coders.size,
        clipsAnswered: clips.length,
        clipsWith2: activity.filter(ls => ls.length >= 2).length,
        answers: activity.reduce((s, ls) => s + ls.length, 0),
        activityAlpha: alpha(activity),
        activityAgreement: pairAgreement(activity),
        activityAgreementMerged: pairAgreement(activity.map(ls => ls.map(merge))),
        interactingAlpha: alpha(interacting),
        interactingAgreement: pairAgreement(interacting),
        interactingYes: mean(interacting.flat().map(x => (x === 'yes' ? 1 : 0)))
      },
      models,
      best: v?.best?.[taskType] || null,
      gold: {
        clips: gold.length,
        clipsAnswered: gold.filter(g => g.answers.length).length,
        answers: answers.length,
        coders: new Set(answers.map(a => a.annotatorName)).size,
        activityCorrect: mean(answers.map(a => (a.activityCorrect ? 1 : 0))),
        interactingCorrect: mean(answers.map(a => (a.interactingCorrect ? 1 : 0))),
        hardest: gold.filter(g => g.answers.length).sort((a, b) => a.activityCorrect - b.activityCorrect ||
          a.interactingCorrect - b.interactingCorrect).slice(0, 5)
          .map(g => ({ videoFilename: g.videoFilename, primaryActivity: g.primaryActivity, anyoneInteracting: g.anyoneInteracting,
            answers: g.answers.length, activityCorrect: g.activityCorrect, interactingCorrect: g.interactingCorrect, disabled: g.disabled }))
      }
    };
  }

  app.get('/api/admin/gallery/summary', requireAdmin, asyncRoute(async (req, res) => {
    const batch = batchOf(req);
    const pool = new Set(await poolOf(batch));
    const v = loadVlm();
    const tasks = {};
    for (const taskType of TASK_TYPES) tasks[taskType] = await taskSummary(taskType, pool, v, batch);
    res.json({ success: true, batch, tasks, vlm: v ? { built: v.built, models: v.models, posthocThreshold: v.posthocThreshold } : null });
  }));

  app.get('/api/admin/gallery/extra', requireAdmin, requireTaskType, asyncRoute(async (req, res) => {
    const batch = batchOf(req);
    const pool = await poolOf(batch);
    const poolSet = new Set(pool);
    const v = loadVlm();
    const t = v?.tasks?.[req.taskType];
    const interaction = {};
    for (const taskType of TASK_TYPES) {
      for (const [video, as] of await mainAnswers(taskType, poolSet, batch)) {
        const answered = as.filter(a => a.anyoneInteracting === 'yes' || a.anyoneInteracting === 'no');
        (interaction[video] ||= {})[taskType] = { yes: answered.filter(a => a.anyoneInteracting === 'yes').length, n: answered.length };
      }
    }
    const ratings = {};
    if (t) for (const video of pool) if (t.clips[video]) ratings[video] = t.clips[video];
    res.json({
      success: true, taskType: req.taskType, interaction, ratings,
      models: v?.models || [], conditions: t?.conditions || [], best: v?.best?.[req.taskType] || null,
      locomotion: v?.locomotion?.[req.taskType] || []
    });
  }));

  app.get('/api/admin/gallery/gold', requireAdmin, requireTaskType, asyncRoute(async (req, res) => {
    const clips = (await goldClips(req.taskType, batchOf(req))).map(g => ({
      ...g,
      key: g.videoFilename,
      src: inTrainingDirs(g.videoFilename) ? `/training-videos/${encodeURIComponent(g.videoFilename)}`
        : `/videos/${encodeURIComponent(g.videoFilename)}`
    }));
    res.json({ success: true, taskType: req.taskType, activities, clips });
  }));
}

module.exports = { register, alpha, pairAgreement };
