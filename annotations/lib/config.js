// config.js - loads config.json + activities.json and resolves run modes

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');

const args = process.argv.slice(2);
const flag = (name, envVar) => args.includes(`--${name}`) || process.env[envVar] === 'true';

// --test: no videos or MongoDB needed (in-memory storage, placeholder videos)
// --dev:  shows skip controls (examples -> practice -> main) and relaxes training gates
const testMode = flag('test', 'TEST_MODE');
const devMode = flag('dev', 'DEV_MODE');

function readJSON(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

const configPath = process.env.CONFIG_PATH || path.join(ROOT, 'config.json');
const activitiesPath = process.env.ACTIVITIES_PATH || path.join(ROOT, 'activities.json');

const config = readJSON(configPath);
const activities = readJSON(activitiesPath);

const taskTypes = ['do', 'see'];
const trainingByTask = { do: config.training, see: config.training };
// The comprehension check in the practice test (activities.json "comprehension"):
// { taskType: [{ id, question, options, answer, explanation }] }
const comprehension = activities.comprehension || {};
// Wording such as "doing" / "seeing" (task types are do and see)
const baseTask = (taskType) => taskType;

// auth.mode: 'accounts' (username/password from users.json), 'prolific' (the PROLIFIC_PID in the
// study link is the coder ID; admins still log in with a password) or 'none' (coders type an ID).
// Test mode uses 'none' unless AUTH_MODE is set explicitly, so the login flow can be tested too.
const AUTH_MODES = ['accounts', 'prolific', 'none'];
const authMode = process.env.AUTH_MODE || (testMode ? 'none' : (config.auth && config.auth.mode) || 'accounts');
if (!AUTH_MODES.includes(authMode)) {
  throw new Error(`auth.mode must be one of ${AUTH_MODES.join(', ')} (got '${authMode}')`);
}

const resolveDir = (dir) => path.isAbsolute(dir) ? dir : path.join(ROOT, dir);

const videos = {
  mainDir: resolveDir(config.videos.mainDir),
  mainListFile: config.videos.mainListFile ? resolveDir(config.videos.mainListFile) : null,
  trainingDirs: config.videos.trainingDirs.map(resolveDir)
};

// Every activity in a task list needs a definition for the info panel. Definitions are per task
// (definitions.do, definitions.see), since e.g. "walking" means something different when seeing.
for (const taskType of taskTypes) {
  for (const label of activities[taskType]) {
    if (!activities.definitions[taskType]?.[label]) {
      console.warn(`⚠ activities.json: no definition for "${label}" (${taskType})`);
    }
  }
}

// Attention checks: clips with an obvious answer slipped into every coder's main-task list, each
// after `after` of the coder's own clips. They are served from mainDir like the main clips.
const attentionChecks = { ...Object.fromEntries(taskTypes.map(t => [t, []])), ...(config.attentionChecks || {}) };
for (const taskType of taskTypes) {
  attentionChecks[taskType] = [...attentionChecks[taskType]].sort((a, b) => a.after - b.after);
  for (const check of attentionChecks[taskType]) {
    if (!activities[taskType].includes(check.primaryActivity)) {
      console.warn(`⚠ config.json: attention check ${check.videoFilename} (${taskType}): "${check.primaryActivity}" is not a ${taskType} activity`);
    }
    if (!testMode && !fs.existsSync(path.join(videos.mainDir, check.videoFilename))) {
      console.warn(`⚠ config.json: attention check video not found in ${videos.mainDir}: ${check.videoFilename}`);
    }
  }
}

// batch: the data collection round (e.g. "pilot-b", "main-v1"). All annotations, assignments,
// training attempts, feedback and task locks are stored under it, so changing it starts every coder
// afresh while the earlier rounds stay in the database.
const batch = config.batch || 'default';

module.exports = {
  ROOT,
  batch,
  testMode,
  devMode,
  authMode,
  // Prolific mode with auth.prolificRequiresLogin: participants arriving from a Prolific link must also log in
  // with the username and password they were given; their Prolific ID is recorded against that username
  prolificRequiresLogin: authMode === 'prolific' && !!(config.auth && config.auth.prolificRequiresLogin),
  // Each coder (admins aside) is given one task, the one with fewer coders so far, and kept to it: always in
  // Prolific mode, and with accounts when config assignTask is true
  assignTask: authMode === 'prolific' || !!config.assignTask,
  usersPath: process.env.USERS_PATH || path.join(ROOT, 'users.json'),
  assignment: config.assignment,
  training: config.training,
  taskTypes,
  baseTask,
  trainingFor: (taskType) => trainingByTask[taskType],
  trainingByTask,
  comprehension,
  videos,
  test: config.test || { fakeVideoCount: 12 },
  attentionChecks,
  activities
};
