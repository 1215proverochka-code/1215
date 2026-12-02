import { Capacitor, registerPlugin } from '@capacitor/core';
import type {
  PhotoAnalysisResult,
  TablePhotoAnalysisResult,
} from '../types/battery';
import {
  analyzeBatteryPhotoLocally,
  analyzeBatteryTablePhotoLocally,
} from './localOcr';

const API_BASE_KEY = 'battery_18650_api_url';

interface NativeGeminiVisionPlugin {
  analyzeImage: (options: {
    imageBase64: string;
    mimeType: string;
    prompt: string;
    models?: string[];
  }) => Promise<{ text: string }>;
}

const GeminiVision = registerPlugin<NativeGeminiVisionPlugin>('GeminiVision');

const NATIVE_SINGLE_PHOTO_PROMPT = [
  'You are reading measurements and text from a photo for an 18650 battery logbook.',
  'The photo can be EITHER:',
  '1) An 18650 battery tester LCD/OLED screen (showing V, A, W, mAh, mR/mΩ, mWh, STA/MODE) with a numbered cell, OR',
  '2) Any handwritten or printed text, paper note, sticker, sleeve marking, label, or screenshot (in Russian or English) containing battery data.',
  'IMPORTANT: The photo may be rotated 90, 180, or 270 degrees. Mentally orient text upright before reading.',
  'CRITICAL: "STOP: 3.4V" is the tester cutoff threshold — NEVER put STOP value into voltage, v1, or v2!',
  'Extract all visible values into strictly valid JSON with keys:',
  '{"cellNumber": string|null, "mr": number|null, "voltage": number|null, "v1": number|null, "v2": number|null, "w": number|null, "a": number|null, "mah": number|null, "mwh": number|null, "testerMode": string|null, "recognizedText": string|null, "notes": string|null}',
  'Rules:',
  '- cellNumber: Handwritten marker number written directly on the 18650 cell wrap (even rotated, e.g. "2"), or text/label ("14", "А2", "два" -> "2"). Ignore factory warnings ("AWARNING").',
  '- mr: Internal resistance in mOhm (mR / mΩ / мОм / сопр).',
  '- voltage: Main live voltage in Volts (V / В) when a single voltage is shown (NEVER STOP threshold).',
  '- v1: Start voltage ONLY if explicitly labeled V1 / нач or first of a pair V1->V2 (otherwise null).',
  '- v2: End voltage ONLY if explicitly labeled V2 / кон or second of a pair V1->V2 (otherwise null — NEVER STOP:3.4V).',
  '- w: Power in Watts (W / Вт).',
  '- a: Current in Amperes (A / А).',
  '- mah: Capacity in mAh (мАч / емкость).',
  '- mwh: Energy in mWh (мВт·ч).',
  '- testerMode: Mode/status if visible (CHG, DSC, DONE).',
  '- recognizedText: Concise faithful transcription (max 280 chars) of the key readable text/numbers on the photo.',
  '- notes: Brief Russian summary of what was extracted or any extra note text.',
].join('\n');

const NATIVE_TABLE_PHOTO_PROMPT = [
  'You are extracting a multi-row table of 18650 lithium-ion battery measurements from a photo of a handwritten paper notebook or printed log sheet.',
  'IMPORTANT: The photo may be rotated 90, 180, or 270 degrees. Mentally orient the page upright so column headers are at the top before reading any row.',
  'Rules:',
  '- Scan every numbered row from top to bottom. Include partially filled rows even if only one measurement cell is filled.',
  '- Skip rows where all measurement columns (MR, V1, V2, W, A, mAh, mWh) are blank.',
  '- Replace decimal commas with dots.',
  '- If MR cell has a slash like "46/60", put 46 in mr and "второй MR: 60" in notes.',
  'Return strictly valid JSON: {"detectedColumns": string[], "summary": string|null, "rows": [{"cellNumber": string|null, "mr": number|null, "v1": number|null, "v2": number|null, "w": number|null, "a": number|null, "mah": number|null, "mwh": number|null, "notes": string|null}]} (max 40 rows).',
].join('\n');

export function getCustomApiBaseUrl(): string {
  try {
    const val = localStorage.getItem(API_BASE_KEY)?.trim() ?? '';
    if (val) return val.replace(/\/+$/, '');
  } catch {
    // ignore
  }
  return '';
}

export function setCustomApiBaseUrl(url: string): void {
  try {
    const clean = url.trim().replace(/\/+$/, '');
    if (clean) localStorage.setItem(API_BASE_KEY, clean);
    else localStorage.removeItem(API_BASE_KEY);
  } catch {
    // ignore
  }
}

function isStandaloneNative(): boolean {
  if (typeof window === 'undefined') return false;
  return Boolean(
    Capacitor.isNativePlatform() ||
      window.location.protocol === 'capacitor:' ||
      window.location.protocol === 'file:'
  );
}

function resolveApiEndpoint(path: string): string | null {
  const custom = getCustomApiBaseUrl();
  if (custom) return `${custom}${path}`;
  if (isStandaloneNative()) return null;
  return path;
}

function parseJsonFromAiText(rawText: string): Record<string, unknown> {
  const cleaned = rawText
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  return JSON.parse(cleaned || '{}') as Record<string, unknown>;
}

function toNumOrNull(val: unknown): number | null {
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (typeof val === 'string') {
    const cleaned = val.trim().replace(',', '.');
    if (!cleaned) return null;
    const parsed = Number(cleaned);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function normalizeSinglePhotoResponse(data: Record<string, unknown>): PhotoAnalysisResult {
  return {
    cellNumber:
      typeof data.cellNumber === 'string'
        ? data.cellNumber.trim() || null
        : data.cellNumber != null
          ? String(data.cellNumber)
          : null,
    mr: toNumOrNull(data.mr),
    voltage: toNumOrNull(data.voltage),
    v1: toNumOrNull(data.v1),
    v2: toNumOrNull(data.v2),
    w: toNumOrNull(data.w),
    a: toNumOrNull(data.a),
    mah: toNumOrNull(data.mah),
    mwh: toNumOrNull(data.mwh),
    testerMode: typeof data.testerMode === 'string' ? data.testerMode.trim() || null : null,
    recognizedText:
      typeof data.recognizedText === 'string' ? data.recognizedText.trim() || null : null,
    notes: typeof data.notes === 'string' ? data.notes.trim() || null : null,
    engine: 'ai',
  };
}

function normalizeTablePhotoResponse(data: Record<string, unknown>): TablePhotoAnalysisResult {
  const rawRows = Array.isArray(data.rows) ? data.rows : [];
  return {
    rows: rawRows
      .filter((item): item is Record<string, unknown> => typeof item === 'object' && item !== null)
      .map((r) => ({
        cellNumber:
          typeof r.cellNumber === 'string'
            ? r.cellNumber.trim() || null
            : r.cellNumber != null
              ? String(r.cellNumber)
              : null,
        mr: toNumOrNull(r.mr),
        v1: toNumOrNull(r.v1),
        v2: toNumOrNull(r.v2),
        w: toNumOrNull(r.w),
        a: toNumOrNull(r.a),
        mah: toNumOrNull(r.mah),
        mwh: toNumOrNull(r.mwh),
        notes: typeof r.notes === 'string' && r.notes.trim() ? r.notes.trim() : null,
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
      ),
    detectedColumns: Array.isArray(data.detectedColumns)
      ? data.detectedColumns.filter((c): c is string => typeof c === 'string')
      : [],
    summary: typeof data.summary === 'string' ? data.summary.trim() || null : null,
    recognizedText:
      typeof data.recognizedText === 'string' ? data.recognizedText.trim() || null : null,
    engine: 'ai',
  };
}

export async function fileToResizedBase64(
  file: Blob,
  maxDimension = 1280
): Promise<{ base64: string; mimeType: string; previewUrl: string }> {
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error('Не удалось прочитать изображение.'));
      image.src = objectUrl;
    });

    let { width, height } = img;
    if (width > maxDimension || height > maxDimension) {
      if (width >= height) {
        height = Math.round((height * maxDimension) / width);
        width = maxDimension;
      } else {
        width = Math.round((width * maxDimension) / height);
        height = maxDimension;
      }
    }

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Ошибка обработки изображения в браузере.');
    }
    ctx.drawImage(img, 0, 0, width, height);

    const dataUrl = canvas.toDataURL('image/jpeg', 0.86);
    const base64 = dataUrl.split(',')[1] ?? '';
    return {
      base64,
      mimeType: 'image/jpeg',
      previewUrl: dataUrl,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export async function analyzeBatteryPhotoWithLocalOcr(
  imageBase64: string,
  mimeType: string
): Promise<PhotoAnalysisResult> {
  return analyzeBatteryPhotoLocally(imageBase64, mimeType);
}

export async function analyzeBatteryTablePhotoWithLocalOcr(
  imageBase64: string,
  mimeType: string
): Promise<TablePhotoAnalysisResult> {
  return analyzeBatteryTablePhotoLocally(imageBase64, mimeType);
}

async function runNativeGemini(
  imageBase64: string,
  mimeType: string,
  prompt: string
): Promise<Record<string, unknown> | null> {
  if (!isStandaloneNative()) return null;
  if (typeof navigator !== 'undefined' && navigator.onLine === false) {
    return null;
  }
  try {
    const result = await GeminiVision.analyzeImage({
      imageBase64,
      mimeType,
      prompt,
      models: ['gemini-3.1-flash-lite', 'gemini-4-hydrogen'],
    });
    return parseJsonFromAiText(result.text || '{}');
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const lower = msg.toLowerCase();
    if (
      msg.includes('NO_API_KEY') ||
      lower.includes('not implemented') ||
      lower.includes('unimplemented')
    ) {
      return null;
    }
    throw new Error(msg || 'Ошибка ИИ-распознавания фото.');
  }
}

export async function analyzeBatteryPhoto(
  imageBase64: string,
  mimeType: string
): Promise<PhotoAnalysisResult> {
  const customUrl = getCustomApiBaseUrl();
  const endpoint = resolveApiEndpoint('/api/analyze-photo');

  if (endpoint) {
    if (typeof navigator !== 'undefined' && navigator.onLine === false) {
      return analyzeBatteryPhotoLocally(imageBase64, mimeType);
    }

    let res: Response;
    try {
      res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ imageBase64, mimeType }),
        signal: AbortSignal.timeout(55000),
      });
    } catch {
      if (customUrl) {
        throw new Error(
          'Нет связи с сервером распознавания. Проверьте интернет или сбросьте адрес сервера в разделе «База АКБ».'
        );
      }
      throw new Error(
        'Не удалось подключиться к серверу распознавания. Проверьте интернет или попробуйте локальный OCR ниже.'
      );
    }

    const contentType = res.headers.get('content-type') ?? '';
    if (contentType.includes('application/json')) {
      const data = (await res.json().catch(() => ({}))) as Record<string, unknown>;
      if (res.ok) {
        return normalizeSinglePhotoResponse(data);
      }
      throw new Error(
        typeof data.error === 'string' && data.error
          ? data.error
          : 'Не удалось распознать текст и показания на фото.'
      );
    }

    if (res.status === 404) {
      return analyzeBatteryPhotoLocally(imageBase64, mimeType);
    }
    if (res.status === 502 || res.status === 503 || res.status === 504) {
      throw new Error(
        `Сервер распознавания временно не ответил (${res.status}). Нажмите «Повторить ИИ-скан» или выберите локальный OCR.`
      );
    }
    throw new Error(`Сервер распознавания вернул неожиданный ответ (${res.status}).`);
  }

  const nativeParsed = await runNativeGemini(
    imageBase64,
    mimeType,
    NATIVE_SINGLE_PHOTO_PROMPT
  );
  if (nativeParsed) {
    return normalizeSinglePhotoResponse(nativeParsed);
  }

  return analyzeBatteryPhotoLocally(imageBase64, mimeType);
}

export async function analyzeBatteryTablePhoto(
  imageBase64: string,
  mimeType: string
): Promise<TablePhotoAnalysisResult> {
  const customUrl = getCustomApiBaseUrl();
  const endpoint = resolveApiEndpoint('/api/analyze-table-photo');

  if (endpoint) {
    if (typeof navigator !== 'undefined' && navigator.onLine === false) {
      return analyzeBatteryTablePhotoLocally(imageBase64, mimeType);
    }

    let res: Response;
    try {
      res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ imageBase64, mimeType }),
        signal: AbortSignal.timeout(75000),
      });
    } catch {
      if (customUrl) {
        throw new Error(
          'Нет связи с сервером распознавания. Проверьте интернет или сбросьте адрес сервера в разделе «База АКБ».'
        );
      }
      throw new Error(
        'Не удалось подключиться к серверу распознавания таблицы. Проверьте интернет или попробуйте локальный OCR ниже.'
      );
    }

    const contentType = res.headers.get('content-type') ?? '';
    if (contentType.includes('application/json')) {
      const data = (await res.json().catch(() => ({}))) as Record<string, unknown>;
      if (res.ok) {
        return normalizeTablePhotoResponse(data);
      }
      throw new Error(
        typeof data.error === 'string' && data.error
          ? data.error
          : 'Не удалось распознать таблицу на фото.'
      );
    }

    if (res.status === 404) {
      return analyzeBatteryTablePhotoLocally(imageBase64, mimeType);
    }
    if (res.status === 502 || res.status === 503 || res.status === 504) {
      throw new Error(
        `Сервер распознавания временно не ответил (${res.status}). Нажмите «Повторить ИИ-скан» или выберите локальный OCR.`
      );
    }
    throw new Error(`Сервер распознавания вернул неожиданный ответ (${res.status}).`);
  }

  const nativeParsed = await runNativeGemini(
    imageBase64,
    mimeType,
    NATIVE_TABLE_PHOTO_PROMPT
  );
  if (nativeParsed) {
    return normalizeTablePhotoResponse(nativeParsed);
  }

  return analyzeBatteryTablePhotoLocally(imageBase64, mimeType);
}
