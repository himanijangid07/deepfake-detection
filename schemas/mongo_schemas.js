const mongoose = require('mongoose');
const { Schema } = mongoose;

const UserSchema = new Schema({
  name: String,
  email: String,
  role: {type: String, enum: ['user','admin'], default: 'user'},
  createdAt: {type: Date, default: Date.now}
});

const MediaSchema = new Schema({
  filename: String,
  originalName: String,
  uploadedBy: {type: Schema.Types.ObjectId, ref: 'User'},
  uploadedAt: {type: Date, default: Date.now},
  type: String // image/video
});

const ResultSchema = new Schema({
  media: {type: Schema.Types.ObjectId, ref: 'Media'},
  fakeProbability: Number,
  modelUsed: String,
  processedAt: {type: Date, default: Date.now}
});

module.exports = { UserSchema, MediaSchema, ResultSchema };
