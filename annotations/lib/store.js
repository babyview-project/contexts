// store.js - persistence for users, annotations, assignments, training attempts and feedback.
// MongoDB in normal runs; an in-memory store in test mode so nothing needs to be installed.
// Everything but users and participants is stored under the current batch (config.batch) and only
// that batch is read back, so a new batch starts every coder afresh. A coder's task lock is per batch.

const crypto = require('crypto');

// Prolific mode: the coder ID that stands in for a Prolific ID everywhere except the participants
// table, so annotations and exports carry no Prolific IDs
const newLocalId = () => 'P' + crypto.randomBytes(4).toString('hex');

// Annotations are unique per (annotator, clip, task, training flag, attempt)
const annotationKey = (a) =>
  [a.annotatorName, a.videoFilename, a.taskType, !!a.isTraining, a.attemptNumber ?? ''].join('|');

function createMemoryStore(batch) {
  const users = new Map();
  const annotations = new Map();
  const assignments = new Map();
  const attempts = new Map();
  const feedback = new Map();
  const participants = new Map(); // Prolific ID -> participant

  const matches = (doc, filter) =>
    Object.entries(filter).every(([k, v]) => v === undefined || doc[k] === v);

  return {
    kind: 'memory',

    async upsertUser(name) {
      if (!users.has(name)) users.set(name, { name, createdAt: new Date() });
      return users.get(name);
    },
    async listUsers() {
      return [...users.values()];
    },
    async claimTaskType(name, taskType) {
      const user = await this.upsertUser(name);
      user.lockedTaskType ||= taskType;
      return user.lockedTaskType;
    },
    // Prolific mode: the participant's local ID (created on their first visit), recording the visit
    async participantVisit(prolificPid, { studyId, sessionId }) {
      if (!participants.has(prolificPid)) {
        participants.set(prolificPid, { prolificPid, localId: newLocalId(), createdAt: new Date() });
      }
      const participant = participants.get(prolificPid);
      Object.assign(participant, { studyId, sessionId, lastVisitAt: new Date() });
      return participant.localId;
    },
    async listParticipants() {
      return [...participants.values()];
    },

    async saveAnnotation(doc, revisions = []) {
      const key = annotationKey(doc);
      const prev = annotations.get(key);
      const saved = { ...prev, ...doc, batch, updatedAt: new Date() };
      if (revisions.length) saved.revisions = [...(prev?.revisions || []), ...revisions];
      annotations.set(key, saved);
      return saved;
    },
    async findAnnotations(filter) {
      return [...annotations.values()].filter(a => matches(a, filter));
    },
    // Every batch with annotations: [{ batch, taskType, isTraining, n }]
    async listBatches() {
      const counts = new Map();
      for (const a of annotations.values()) {
        const k = `${a.batch}|${a.taskType}|${!!a.isTraining}`;
        counts.set(k, (counts.get(k) || 0) + 1);
      }
      return [...counts].map(([k, n]) => { const [b, t, tr] = k.split('|'); return { batch: b, taskType: t, isTraining: tr === 'true', n }; });
    },

    async getAssignment(annotatorName, taskType) {
      return assignments.get(`${annotatorName}|${taskType}`) || null;
    },
    async createAssignment(doc) {
      const saved = { ...doc, batch, createdAt: new Date() };
      assignments.set(`${doc.annotatorName}|${doc.taskType}`, saved);
      return saved;
    },
    async listAssignments(taskType, otherBatch) {
      return [...assignments.values()].filter(a => (!taskType || a.taskType === taskType) && (!otherBatch || a.batch === otherBatch));
    },

    async saveTrainingAttempt(doc) {
      const saved = { ...doc, batch, createdAt: new Date() };
      attempts.set(`${doc.annotatorName}|${doc.taskType}|${doc.attemptNumber}`, saved);
      return saved;
    },
    async listTrainingAttempts(filter) {
      return [...attempts.values()]
        .filter(a => matches(a, filter))
        .sort((a, b) => a.attemptNumber - b.attemptNumber);
    },
    async saveFeedback(doc) {
      const saved = { ...doc, batch, updatedAt: new Date() };
      feedback.set(`${doc.annotatorName}|${doc.taskType}`, saved);
      return saved;
    },
    async listFeedback() {
      return [...feedback.values()];
    }
  };
}

// storedTaskTypes ({ appName: storedName }) stores a task under another name in the
// database; the app only ever sees its own names
async function createMongoStore(mongoUri, batch, { storedTaskTypes = null } = {}) {
  const toDb = (t) => (storedTaskTypes && storedTaskTypes[t]) || t;
  const fromDbMap = Object.fromEntries(Object.entries(storedTaskTypes || {}).map(([app, db]) => [db, app]));
  const fromDb = (t) => fromDbMap[t] || t;
  const out = (doc) => doc && (doc.taskType !== undefined ? { ...doc, taskType: fromDb(doc.taskType) } : doc);
  const outAll = (docs) => docs.map(out);
  const mongoose = require('mongoose');
  const { taskTypes } = require('./config');
  await mongoose.connect(mongoUri);
  console.log('✓ Connected to MongoDB');

  const User = mongoose.model('User', new mongoose.Schema({
    name: { type: String, required: true, unique: true },
    // Prolific mode: the one task this coder may do in each batch, fixed when they first start one
    lockedTaskTypes: { type: mongoose.Schema.Types.Mixed, default: {} },
    createdAt: { type: Date, default: Date.now }
  }));

  const AnnotationSchema = new mongoose.Schema({
    batch: { type: String, required: true },
    annotatorName: { type: String, required: true, index: true },
    videoFilename: { type: String, required: true, index: true },
    taskType: { type: String, enum: taskTypes, default: 'do' },
    isTraining: { type: Boolean, default: false },
    attemptNumber: { type: Number, default: null },
    isAttentionCheck: { type: Boolean, default: false },
    primaryActivity: { type: String, required: true },
    primaryActivityOther: String,
    anyoneInteracting: { type: String, required: true },
    note: { type: String, default: '' },   // optional free-text note from the coder
    // Changes to a saved answer made later by an admin: [{ field, from, to, why, at }]
    revisions: { type: [mongoose.Schema.Types.Mixed], default: undefined },
    updatedAt: { type: Date, default: Date.now }
  });
  AnnotationSchema.index({ batch: 1, annotatorName: 1, videoFilename: 1, taskType: 1, isTraining: 1, attemptNumber: 1 });
  const Annotation = mongoose.model('Annotation', AnnotationSchema);

  const AssignmentSchema = new mongoose.Schema({
    batch: { type: String, required: true },
    annotatorName: { type: String, required: true },
    taskType: { type: String, required: true },
    videos: [String],
    createdAt: { type: Date, default: Date.now }
  });
  AssignmentSchema.index({ batch: 1, annotatorName: 1, taskType: 1 }, { unique: true });
  const Assignment = mongoose.model('Assignment', AssignmentSchema);

  const TrainingAttemptSchema = new mongoose.Schema({
    batch: { type: String, required: true },
    annotatorName: { type: String, required: true, index: true },
    taskType: { type: String, required: true },
    attemptNumber: { type: Number, required: true },
    nCorrect: Number,
    nTotal: Number,
    score: Number,
    passed: Boolean,
    devMode: Boolean,
    results: mongoose.Schema.Types.Mixed,
    comprehension: mongoose.Schema.Types.Mixed,
    createdAt: { type: Date, default: Date.now }
  });
  TrainingAttemptSchema.index({ batch: 1, annotatorName: 1, taskType: 1, attemptNumber: 1 }, { unique: true });
  const TrainingAttempt = mongoose.model('TrainingAttempt', TrainingAttemptSchema);

  // One comment per coder and task, from the feedback screen at the end; resubmitting replaces it
  const FeedbackSchema = new mongoose.Schema({
    batch: { type: String, required: true },
    annotatorName: { type: String, required: true },
    taskType: { type: String, required: true },
    outcome: String, // 'completed' or 'failedTraining'
    text: String,
    updatedAt: { type: Date, default: Date.now }
  });
  FeedbackSchema.index({ batch: 1, annotatorName: 1, taskType: 1 }, { unique: true });
  const Feedback = mongoose.model('Feedback', FeedbackSchema);

  // Prolific mode: the only place Prolific IDs are stored. Everything else uses localId.
  // STUDY_ID and SESSION_ID are from the participant's latest visit.
  const Participant = mongoose.model('Participant', new mongoose.Schema({
    prolificPid: { type: String, required: true, unique: true },
    localId: { type: String, required: true, unique: true },
    studyId: String,
    sessionId: String,
    createdAt: { type: Date, default: Date.now },
    lastVisitAt: Date
  }));

  // Annotations from before taskType existed have no taskType and count as 'do'
  const storedTypes = [...new Set(taskTypes.map(toDb))];
  const taskFilter = (appTaskType) => {
    const taskType = appTaskType && toDb(appTaskType);
    return taskType === 'do' ? { taskType: { $nin: storedTypes.filter(t => t !== 'do') } } : taskType ? { taskType } : {};
  };

  const clean = (filter) =>
    Object.fromEntries(Object.entries(filter).filter(([, v]) => v !== undefined));

  // The unique indexes now include the batch; drop the old ones without it
  for (const model of [Annotation, Assignment, TrainingAttempt, Feedback]) await model.syncIndexes();

  // The user's task lock in this batch, as lockedTaskType
  const lockKey = `lockedTaskTypes.${batch}`;
  const withLock = (user) => user && { ...user, lockedTaskType: user.lockedTaskTypes?.[batch] && fromDb(user.lockedTaskTypes[batch]) };

  return {
    kind: 'mongo',
    sessionMongoUrl: mongoUri,

    async upsertUser(name) {
      return withLock(await User.findOneAndUpdate({ name }, { $setOnInsert: { name } }, { upsert: true, new: true }).lean());
    },
    async listUsers() {
      return (await User.find().lean()).map(withLock);
    },
    // Locks the coder to taskType unless they are already locked to a task; returns their task
    async claimTaskType(name, taskType) {
      await this.upsertUser(name);
      await User.updateOne({ name, [lockKey]: { $in: [null] } }, { $set: { [lockKey]: toDb(taskType) } });
      return withLock(await User.findOne({ name }).lean()).lockedTaskType;
    },
    // Prolific mode: the participant's local ID (created on their first visit), recording the visit
    async participantVisit(prolificPid, { studyId, sessionId }) {
      const visit = { studyId, sessionId, lastVisitAt: new Date() };
      for (let tries = 0; ; tries++) {
        try {
          const participant = await Participant.findOneAndUpdate({ prolificPid },
            { $set: visit, $setOnInsert: { localId: newLocalId() } }, { upsert: true, new: true }).lean();
          return participant.localId;
        } catch (err) {
          // Duplicate key: two first visits at once, or (very rarely) a local ID already taken
          if (err.code !== 11000 || tries >= 3) throw err;
        }
      }
    },
    async listParticipants() {
      return Participant.find().sort({ createdAt: 1 }).lean();
    },

    async saveAnnotation(doc, revisions = []) {
      const key = {
        batch,
        annotatorName: doc.annotatorName,
        videoFilename: doc.videoFilename,
        taskType: toDb(doc.taskType),
        isTraining: !!doc.isTraining,
        attemptNumber: doc.attemptNumber ?? null
      };
      const update = { $set: { ...doc, ...key, updatedAt: new Date() } };
      if (revisions.length) update.$push = { revisions: { $each: revisions } };
      return out(await Annotation.findOneAndUpdate(key, update,
        { upsert: true, new: true, runValidators: true }).lean());
    },
    // Every batch with annotations: [{ batch, taskType, isTraining, n }]
    async listBatches() {
      const rows = await Annotation.aggregate([{ $group: {
        _id: { batch: '$batch', taskType: '$taskType', isTraining: { $eq: ['$isTraining', true] } }, n: { $sum: 1 } } }]);
      return rows.map(r => ({ batch: r._id.batch, taskType: fromDb(r._id.taskType), isTraining: r._id.isTraining, n: r.n }));
    },
    // Pass batch to read another batch than the current one
    async findAnnotations({ taskType, isTraining, ...rest }) {
      const filter = { batch, ...clean(rest), ...taskFilter(taskType) };
      // Older documents may be missing isTraining
      if (isTraining === false) filter.isTraining = { $ne: true };
      if (isTraining === true) filter.isTraining = true;
      return outAll(await Annotation.find(filter).lean());
    },

    async getAssignment(annotatorName, taskType) {
      return out(await Assignment.findOne({ batch, annotatorName, taskType: toDb(taskType) }).lean());
    },
    async createAssignment(doc) {
      return out((await Assignment.create({ ...doc, taskType: toDb(doc.taskType), batch })).toObject());
    },
    // otherBatch reads another batch than the current one
    async listAssignments(taskType, otherBatch) {
      const b = otherBatch || batch;
      return outAll(await Assignment.find(taskType ? { batch: b, taskType: toDb(taskType) } : { batch: b }).lean());
    },

    async saveTrainingAttempt(doc) {
      const key = { batch, annotatorName: doc.annotatorName, taskType: toDb(doc.taskType), attemptNumber: doc.attemptNumber };
      return out(await TrainingAttempt.findOneAndUpdate(key, { ...doc, ...key }, { upsert: true, new: true }).lean());
    },
    async listTrainingAttempts(filter) {
      const f = clean(filter || {});
      if (f.taskType) f.taskType = toDb(f.taskType);
      return outAll(await TrainingAttempt.find({ batch, ...f }).sort({ attemptNumber: 1 }).lean());
    },
    async saveFeedback(doc) {
      const key = { batch, annotatorName: doc.annotatorName, taskType: toDb(doc.taskType) };
      return out(await Feedback.findOneAndUpdate(key, { ...doc, ...key, updatedAt: new Date() }, { upsert: true, new: true }).lean());
    },
    async listFeedback(otherBatch) {
      return outAll(await Feedback.find({ batch: otherBatch || batch }).sort({ updatedAt: 1 }).lean());
    }
  };
}

module.exports = { createMemoryStore, createMongoStore };
