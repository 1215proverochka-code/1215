import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ALLOWED_MIME_TYPES = new Set([
  'image/jpeg',
  'image/jpg',
  'image/png',
  'image/webp',
  'image/heic',
  'image/heif',
]);

interface AnalyzePhotoBody {
  imageBase64?: unknown;
  mimeType?: unknown;
}

function parseModelJson(rawText: string): Record<string, unknown> {
  const cleaned = rawText
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  return JSON.parse(cleaned || '{}') as Record<string, unknown>;
}

function getAiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function generateWithModelFallback(
  ai: GoogleGenAI,
  buildRequest: (modelName: string, thinkingLevel: ThinkingLevel) => Parameters<typeof ai.models.generateContent>[0],
  logTag: string
): Promise<Awaited<ReturnType<typeof ai.models.generateContent>>> {
  const candidates: Array<{ model: string; thinking: ThinkingLevel }> = [
    { model: 'gemini-3.1-flash-lite', thinking: ThinkingLevel.MINIMAL },
    { model: 'gemini-4-hydrogen', thinking: ThinkingLevel.LOW },
  ];
  let lastError: unknown = null;
  const attemptsLog: string[] = [];

  for (let i = 0; i < candidates.length; i++) {
    const { model, thinking } = candidates[i];
    if (i > 0) {
      await new Promise((resolve) => setTimeout(resolve, 300));
    }
    const t0 = Date.now();
    try {
      return await ai.models.generateContent(buildRequest(model, thinking));
    } catch (err) {
      lastError = err;
      const elapsed = Date.now() - t0;
      const msg = err instanceof Error ? err.message : String(err);
      const name = err instanceof Error ? err.name : '';
      const entry = `${model}(${elapsed}ms): ${name} ${msg.slice(0, 120)}`;
      attemptsLog.push(entry);
      console.warn(`[${logTag}]`, entry);

      const isTransient =
        msg.includes('503') ||
        msg.includes('UNAVAILABLE') ||
        msg.includes('502') ||
        msg.includes('504') ||
        msg.includes('500') ||
        msg.includes('429') ||
        msg.includes('408') ||
        msg.includes('404') ||
        msg.includes('NOT_FOUND') ||
        name === 'TimeoutError' ||
        name === 'AbortError' ||
        msg.includes('aborted');
      if (!isTransient) {
        throw err;
      }
    }
  }

  const finalErr = lastError instanceof Error ? lastError : new Error(String(lastError ?? '503 UNAVAILABLE'));
  (finalErr as Error & { attemptsLog?: string[] }).attemptsLog = attemptsLog;
  throw finalErr;
}

async function startServer() {
  const app = express();
  const httpServer = http.createServer(app);
  app.use(express.json({ limit: '12mb' }));

  app.use('/api', (req, res, next) => {
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
    if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }
    next();
  });

  app.post('/api/analyze-photo', async (req, res) => {
    try {
      const body = req.body as AnalyzePhotoBody;
      const rawBase64 = typeof body?.imageBase64 === 'string' ? body.imageBase64.trim() : '';
      const rawMime = typeof body?.mimeType === 'string' ? body.mimeType.trim().toLowerCase() : 'image/jpeg';

      if (!rawBase64) {
        res.status(400).json({ error: 'Не передано изображение для распознавания.' });
        return;
      }

      const normalizedMime = rawMime === 'image/jpg' ? 'image/jpeg' : rawMime;
      if (!ALLOWED_MIME_TYPES.has(normalizedMime)) {
        res.status(400).json({ error: 'Неподдерживаемый формат изображения. Используйте JPEG, PNG или WebP.' });
        return;
      }

      const base64Clean = rawBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '');
      if (base64Clean.length > 14_000_000) {
        res.status(413).json({ error: 'Изображение слишком большое. Попробуйте уменьшить размер фото.' });
        return;
      }

      const ai = getAiClient();
      if (!ai) {
        res.status(503).json({
          error: 'API-ключ Gemini не настроен. Добавьте GEMINI_API_KEY в Settings > Secrets для распознавания по фото.',
        });
        return;
      }

      const promptText = [
        'You are reading battery measurements and text from a photo for an 18650 lithium-ion cell logbook.',
        'The image can be EITHER:',
        '1) A photo of an 18650 battery tester LCD/OLED screen (showing V, A, W, mAh, mR/mΩ, mWh, STA/MODE) with a numbered 18650 cell, OR',
        '2) Any handwritten or printed text on paper, a sticker, a battery wrap, a label, or a screenshot (in Russian or English) containing cell measurements or notes.',
        'IMPORTANT: The photo may be rotated 90, 180, or 270 degrees. Mentally orient all LCD text, handwriting, and labels upright before reading.',
        'CRITICAL RULE FOR TESTER SCREENS: "STOP: 3.4V" (or similar STOP threshold) is the tester cutoff setting, NOT a battery measurement — NEVER put the STOP value into voltage, v1, or v2!',
        'Extract all clearly visible values into JSON:',
        '- cellNumber: Look carefully at handwritten marker digits written directly on the 18650 battery wrap/body (even if rotated/upside down, e.g. "2" on blue sleeve) or handwritten/printed text (e.g. "2", "14", "А2", or Russian words "прописью" like "один", "два", "пять" -> "1", "2", "5"). Ignore factory printed warnings ("AWARNING", "Disfiguring...").',
        '- mr: Internal resistance in milliohms (next to "mR", "mΩ", "мОм", "сопр", "IR", e.g. "00039 mR" -> 39).',
        '- voltage: Main live battery voltage in Volts when a single live voltage is shown (e.g. "4.16V" -> 4.16). NEVER use STOP cutoff voltage.',
        '- v1: Start voltage in Volts ONLY if explicitly labeled V1 / нач or first of a V1 -> V2 pair in text (otherwise null).',
        '- v2: End voltage in Volts ONLY if explicitly labeled V2 / кон or second of a V1 -> V2 pair in text (otherwise null — NEVER put STOP:3.4V here).',
        '- w: Power in Watts (ending in "W" or "Вт", e.g. "1.79W" -> 1.79).',
        '- a: Current in Amperes (ending in "A" or "А", e.g. "0.43A" -> 0.43).',
        '- mah: Capacity in mAh ("mAh", "мАч", "емкость", e.g. "00800mAh" -> 800).',
        '- mwh: Energy in mWh ("mWh", "мВт·ч", e.g. "03321mWh" -> 3321).',
        '- testerMode: Status/mode shown on screen if visible (e.g. "CHG", "DSC", "DONE").',
        '- recognizedText: Faithful concise transcription (max 280 chars) of the key readable text and numbers visible on the photo.',
        '- notes: Brief Russian summary of what was read or any extra textual note on the photo.',
        'Replace decimal commas with dots. Return null if a numeric field is absent or unreadable.',
      ].join('\n');

      const generateRequestConfig = (modelName: string, thinkingLevel: ThinkingLevel) => ({
        model: modelName,
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: normalizedMime,
                data: base64Clean,
              },
            },
            { text: promptText },
          ],
        },
        config: {
          abortSignal: AbortSignal.timeout(12000),
          thinkingConfig: {
            thinkingLevel,
          },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              cellNumber: {
                type: Type.STRING,
                nullable: true,
                description: 'Serial number or label of the 18650 cell, e.g. "2"',
              },
              mr: {
                type: Type.NUMBER,
                nullable: true,
                description: 'Internal resistance in mR / mOhm',
              },
              voltage: {
                type: Type.NUMBER,
                nullable: true,
                description: 'Single main live cell voltage in Volts',
              },
              v1: {
                type: Type.NUMBER,
                nullable: true,
                description: 'Explicit start voltage V1 in Volts if shown in text',
              },
              v2: {
                type: Type.NUMBER,
                nullable: true,
                description: 'Explicit end voltage V2 in Volts if shown in text',
              },
              w: {
                type: Type.NUMBER,
                nullable: true,
                description: 'Power in Watts',
              },
              a: {
                type: Type.NUMBER,
                nullable: true,
                description: 'Current in Amperes',
              },
              mah: {
                type: Type.NUMBER,
                nullable: true,
                description: 'Capacity in mAh',
              },
              mwh: {
                type: Type.NUMBER,
                nullable: true,
                description: 'Energy in mWh',
              },
              testerMode: {
                type: Type.STRING,
                nullable: true,
                description: 'Mode or status shown on the tester LCD (e.g. CHG, DSC)',
              },
              recognizedText: {
                type: Type.STRING,
                nullable: true,
                description: 'Concise transcription of readable text from the photo',
              },
              notes: {
                type: Type.STRING,
                nullable: true,
                description: 'Short Russian summary of recognized data',
              },
            },
          },
        },
      });

      const response = await generateWithModelFallback(
        ai,
        generateRequestConfig,
        'analyze-photo'
      );

      const rawText = (response.text ?? '{}').trim();
      let parsed: Record<string, unknown>;
      try {
        parsed = parseModelJson(rawText);
      } catch {
        res.status(502).json({ error: 'Не удалось разобрать ответ распознавания. Попробуйте сделать более чёткое фото.' });
        return;
      }

      const toNum = (v: unknown): number | null => {
        if (typeof v === 'number' && Number.isFinite(v)) return v;
        if (typeof v === 'string') {
          const cleaned = v.trim().replace(',', '.');
          if (!cleaned) return null;
          const n = Number(cleaned);
          return Number.isFinite(n) ? n : null;
        }
        return null;
      };

      res.json({
        cellNumber:
          typeof parsed.cellNumber === 'string'
            ? parsed.cellNumber.trim() || null
            : parsed.cellNumber != null
              ? String(parsed.cellNumber)
              : null,
        mr: toNum(parsed.mr),
        voltage: toNum(parsed.voltage),
        v1: toNum(parsed.v1),
        v2: toNum(parsed.v2),
        w: toNum(parsed.w),
        a: toNum(parsed.a),
        mah: toNum(parsed.mah),
        mwh: toNum(parsed.mwh),
        testerMode: typeof parsed.testerMode === 'string' ? parsed.testerMode.trim() || null : null,
        recognizedText:
          typeof parsed.recognizedText === 'string' ? parsed.recognizedText.trim() || null : null,
        notes: typeof parsed.notes === 'string' ? parsed.notes.trim() || null : null,
        engine: 'ai',
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const name = err instanceof Error ? err.name : '';
      const attemptsLog = (err as { attemptsLog?: string[] } | null)?.attemptsLog;
      if (name === 'TimeoutError' || name === 'AbortError' || message.includes('aborted')) {
        res.status(504).json({
          error: 'Превышено время ожидания распознавания. Попробуйте повторить скан.',
        });
        return;
      }
      console.error('Photo analysis error:', message, attemptsLog);
      if (message.includes('PERMISSION_DENIED') || message.includes('API_KEY_INVALID') || message.includes('403')) {
        res.status(403).json({
          error: 'Ошибка доступа к Gemini API. Проверьте ключ в панели Settings > Secrets.',
        });
        return;
      }
      if (message.includes('RESOURCE_EXHAUSTED') || message.includes('429')) {
        res.status(429).json({
          error: 'Превышен лимит запросов к API распознавания. Повторите попытку чуть позже.',
        });
        return;
      }
      if (message.includes('UNAVAILABLE') || message.includes('503')) {
        res.status(503).json({
          error: 'Сервис распознавания временно перегружен. Нажмите «Повторить скан» через пару секунд.',
        });
        return;
      }
      if (message.includes('NOT_FOUND') || message.includes('404')) {
        res.status(502).json({
          error: 'Модель распознавания недоступна. Проверьте настройки API.',
        });
        return;
      }
      res.status(500).json({
        error: 'Не удалось распознать фото. Попробуйте сделать более чёткий снимок и повторить скан.',
      });
    }
  });

  app.post('/api/analyze-table-photo', async (req, res) => {
    try {
      const body = req.body as AnalyzePhotoBody;
      const rawBase64 = typeof body?.imageBase64 === 'string' ? body.imageBase64.trim() : '';
      const rawMime = typeof body?.mimeType === 'string' ? body.mimeType.trim().toLowerCase() : 'image/jpeg';

      if (!rawBase64) {
        res.status(400).json({ error: 'Не передано изображение таблицы для распознавания.' });
        return;
      }

      const normalizedMime = rawMime === 'image/jpg' ? 'image/jpeg' : rawMime;
      if (!ALLOWED_MIME_TYPES.has(normalizedMime)) {
        res.status(400).json({ error: 'Неподдерживаемый формат изображения. Используйте JPEG, PNG или WebP.' });
        return;
      }

      const base64Clean = rawBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '');
      if (base64Clean.length > 14_000_000) {
        res.status(413).json({ error: 'Изображение слишком большое. Попробуйте уменьшить размер фото.' });
        return;
      }

      const ai = getAiClient();
      if (!ai) {
        res.status(503).json({
          error: 'API-ключ Gemini не настроен. Добавьте GEMINI_API_KEY в Settings > Secrets для распознавания по фото.',
        });
        return;
      }

      const tablePromptText = [
        'You are extracting a multi-row table of 18650 lithium-ion battery measurements from a photo of a handwritten paper notebook or printed log sheet.',
        'IMPORTANT: The photo may be rotated 90, 180, or 270 degrees. Mentally orient the page upright so column headers are at the top before reading any row.',
        'Look carefully at every column header (e.g. №, MR, V1, V2, W, W1, W2, A, A1, A2, mAh, MAh, mWh, MWh) and align every cell vertically under its exact column.',
        'Rules for each row:',
        '- Scan EVERY numbered row from top to bottom! Include partially filled rows even if only ONE measurement cell (such as MR alone, like row №2 with MR = 39) is written.',
        '- Skip ONLY rows where ALL measurement columns (MR, V1, V2, W, A, mAh, mWh) are completely blank.',
        '- Replace decimal commas with dots (e.g. "4,16" -> 4.16, "0,50" -> 0.50, "0,12" -> 0.12).',
        '- cellNumber: The battery serial number in the № column (digits like "1", "2", or Russian words "прописью" converted to digits).',
        '- mr: Internal resistance in milliohms. If a cell contains a slash separating two readings like "46/60", put the first value (46) into mr and record "второй MR: 60" in notes.',
        '- v1: Voltage in column V1 (or start voltage).',
        '- v2: Voltage in column V2 (or end voltage).',
        '- w: Power in Watts (column W, W1, or W2).',
        '- a: Current in Amperes (column A, A1, or A2) — inspect carefully next to column W.',
        '- mah: Capacity in mAh (column mAh / MAh).',
        '- mwh: Energy in mWh (column mWh / MWh).',
        '- notes: Optional short Russian note (under 30 chars) for any extra detail in that row (e.g. second split value like "второй MR: 60").',
        'Return strictly valid JSON object with keys: {"detectedColumns": string[], "summary": string|null, "rows": [{"cellNumber": string|null, "mr": number|null, "v1": number|null, "v2": number|null, "w": number|null, "a": number|null, "mah": number|null, "mwh": number|null, "notes": string|null}]}.',
        'Stop immediately after the last filled row (max 40 rows, never repeat or pad blank rows).',
      ].join('\n');

      const generateTableRequest = (modelName: string, thinkingLevel: ThinkingLevel) => ({
        model: modelName,
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: normalizedMime,
                data: base64Clean,
              },
            },
            { text: tablePromptText },
          ],
        },
        config: {
          abortSignal: AbortSignal.timeout(11000),
          thinkingConfig: {
            thinkingLevel,
          },
          responseMimeType: 'application/json',
        },
      });

      const response = await generateWithModelFallback(
        ai,
        generateTableRequest,
        'analyze-table-photo'
      );

      const rawText = (response.text ?? '{}').trim();
      let parsed: Record<string, unknown>;
      try {
        parsed = parseModelJson(rawText);
      } catch {
        res.status(502).json({ error: 'Не удалось разобрать таблицу с фото. Попробуйте сделать более чёткий снимок.' });
        return;
      }

      const toNumOrNull = (val: unknown): number | null => {
        if (typeof val === 'number' && Number.isFinite(val)) return val;
        if (typeof val === 'string') {
          const cleaned = val.trim().replace(',', '.');
          if (!cleaned) return null;
          const n = Number(cleaned);
          return Number.isFinite(n) ? n : null;
        }
        return null;
      };

      const rawRows = Array.isArray(parsed.rows) ? parsed.rows : [];
      const rows = rawRows
        .filter((item): item is Record<string, unknown> => typeof item === 'object' && item !== null)
        .map((row) => ({
          cellNumber:
            typeof row.cellNumber === 'string'
              ? row.cellNumber.trim()
              : row.cellNumber != null
              ? String(row.cellNumber)
              : null,
          mr: toNumOrNull(row.mr),
          v1: toNumOrNull(row.v1),
          v2: toNumOrNull(row.v2),
          w: toNumOrNull(row.w),
          a: toNumOrNull(row.a),
          mah: toNumOrNull(row.mah),
          mwh: toNumOrNull(row.mwh),
          notes: typeof row.notes === 'string' && row.notes.trim() ? row.notes.trim() : null,
        }))
        .filter(
          (row) =>
            row.mr !== null ||
            row.v1 !== null ||
            row.v2 !== null ||
            row.w !== null ||
            row.a !== null ||
            row.mah !== null ||
            row.mwh !== null
        );

      res.json({
        rows,
        detectedColumns: Array.isArray(parsed.detectedColumns)
          ? parsed.detectedColumns.filter((c): c is string => typeof c === 'string')
          : [],
        summary: typeof parsed.summary === 'string' ? parsed.summary.trim() : null,
        engine: 'ai',
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const name = err instanceof Error ? err.name : '';
      if (name === 'TimeoutError' || name === 'AbortError' || message.includes('aborted')) {
        res.status(504).json({
          error: 'Превышено время ожидания распознавания таблицы. Попробуйте повторить скан.',
        });
        return;
      }
      console.error('Table photo analysis error:', message);
      if (message.includes('PERMISSION_DENIED') || message.includes('API_KEY_INVALID') || message.includes('403')) {
        res.status(403).json({
          error: 'Ошибка доступа к Gemini API. Проверьте ключ в панели Settings > Secrets.',
        });
        return;
      }
      if (message.includes('RESOURCE_EXHAUSTED') || message.includes('429')) {
        res.status(429).json({
          error: 'Превышен лимит запросов к API распознавания. Повторите попытку чуть позже.',
        });
        return;
      }
      if (message.includes('UNAVAILABLE') || message.includes('503')) {
        res.status(503).json({
          error: 'Сервис распознавания временно перегружен. Нажмите «Повторить скан» через пару секунд.',
        });
        return;
      }
      res.status(500).json({
        error: 'Не удалось распознать таблицу на фото. Сделайте снимок ровнее и при хорошем освещении.',
      });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const disableHmr = process.env.DISABLE_HMR === 'true';
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: disableHmr ? false : { server: httpServer },
        ws: { server: httpServer },
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found');
      }
    });
  }

  const port = Number(process.env.PORT) || 3000;
  httpServer.listen(port, '0.0.0.0', () => {
    console.log(`Server running on http://0.0.0.0:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
