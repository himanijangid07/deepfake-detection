const express = require('express');
const cors = require('cors');
const multer = require('multer');

const app = express();
app.use(express.json());
app.use(cors());

const upload = multer({ dest: 'uploads/' });

app.get('/health', (req, res) => {
  res.json({ status: 'ok', timestamp: Date.now() });
});

app.post('/api/infer', upload.single('file'), (req, res) => {
  res.json({
    fake_probability: 0.12,
    model: 'baseline-tiny',
    message: 'Stub response. Replace with real inference.'
  });
});

const PORT = process.env.PORT || 8000;
app.listen(PORT, () => console.log(`Server running on port ${PORT}`));
