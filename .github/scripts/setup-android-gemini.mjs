import fs from 'node:fs';
import path from 'node:path';

const pkgDir = path.resolve('android/app/src/main/java/com/lab18650/app');
fs.mkdirSync(pkgDir, { recursive: true });

const apiKey = (process.env.GEMINI_API_KEY || '').trim();

const secretConfigJava = `package com.lab18650.app;

public final class GeminiSecretConfig {
    public static final String API_KEY = ${JSON.stringify(apiKey)};

    private GeminiSecretConfig() {}
}
`;

const pluginJava = `package com.lab18650.app;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONArray;
import org.json.JSONObject;

@CapacitorPlugin(name = "GeminiVision")
public class GeminiVisionPlugin extends Plugin {

    private static final ExecutorService EXECUTOR = Executors.newSingleThreadExecutor();

    private static String safeString(PluginCall call, String key, String fallback) {
        String val = call.getString(key);
        if (val == null || "null".equals(val)) {
            return fallback;
        }
        return val.trim();
    }

    @PluginMethod
    public void analyzeImage(PluginCall call) {
        final String apiKey = GeminiSecretConfig.API_KEY == null ? "" : GeminiSecretConfig.API_KEY.trim();
        if (apiKey.isEmpty()) {
            call.reject("NO_API_KEY");
            return;
        }

        String rawBase64 = safeString(call, "imageBase64", "");
        int commaIdx = rawBase64.indexOf(";base64,");
        if (rawBase64.startsWith("data:") && commaIdx > 0) {
            rawBase64 = rawBase64.substring(commaIdx + 8).trim();
        }
        final String imageBase64 = rawBase64;
        String rawMime = safeString(call, "mimeType", "image/jpeg").toLowerCase();
        final String mimeType = "image/jpg".equals(rawMime) ? "image/jpeg" : rawMime;
        final String prompt = safeString(call, "prompt", "");
        if (imageBase64.isEmpty() || prompt.isEmpty()) {
            call.reject("Не передано изображение или запрос для распознавания.");
            return;
        }

        final List<String> models = new ArrayList<>();
        JSArray reqModels = call.getArray("models");
        if (reqModels != null) {
            for (int i = 0; i < reqModels.length(); i++) {
                String m = reqModels.optString(i, "").trim();
                if (!m.isEmpty()) {
                    models.add(m);
                }
            }
        }
        if (models.isEmpty()) {
            models.add("gemini-4-hydrogen");
            models.add("gemini-3.1-flash-lite");
        }

        EXECUTOR.execute(() -> {
            String lastError = "Ошибка ИИ-распознавания фото.";
            for (int i = 0; i < models.size(); i++) {
                String model = models.get(i);
                boolean includeThinking = true;
                for (int attempt = 0; attempt < 2; attempt++) {
                    HttpURLConnection conn = null;
                    try {
                        if (i > 0 && attempt == 0) {
                            Thread.sleep(350);
                        }
                        URL url = new URL(
                            "https://generativelanguage.googleapis.com/v1beta/models/"
                                + model
                                + ":generateContent"
                        );
                        conn = (HttpURLConnection) url.openConnection();
                        conn.setRequestMethod("POST");
                        conn.setConnectTimeout(15000);
                        conn.setReadTimeout(35000);
                        conn.setDoOutput(true);
                        conn.setRequestProperty("Content-Type", "application/json; charset=UTF-8");
                        conn.setRequestProperty("x-goog-api-key", apiKey);

                        JSONObject inlineData = new JSONObject();
                        inlineData.put("mime_type", mimeType);
                        inlineData.put("data", imageBase64);

                        JSONObject imagePart = new JSONObject();
                        imagePart.put("inline_data", inlineData);

                        JSONObject textPart = new JSONObject();
                        textPart.put("text", prompt);

                        JSONArray parts = new JSONArray();
                        parts.put(imagePart);
                        parts.put(textPart);

                        JSONObject content = new JSONObject();
                        content.put("parts", parts);

                        JSONArray contents = new JSONArray();
                        contents.put(content);

                        JSONObject generationConfig = new JSONObject();
                        generationConfig.put("responseMimeType", "application/json");
                        if (includeThinking) {
                            JSONObject thinkingConfig = new JSONObject();
                            thinkingConfig.put("thinkingLevel", "LOW");
                            generationConfig.put("thinkingConfig", thinkingConfig);
                        }

                        JSONObject payload = new JSONObject();
                        payload.put("contents", contents);
                        payload.put("generationConfig", generationConfig);

                        byte[] bodyBytes = payload.toString().getBytes(StandardCharsets.UTF_8);
                        try (OutputStream os = conn.getOutputStream()) {
                            os.write(bodyBytes);
                        }

                        int status = conn.getResponseCode();
                        InputStream stream = status >= 200 && status < 300
                            ? conn.getInputStream()
                            : conn.getErrorStream();
                        String responseBody = readStream(stream);

                        if (status >= 200 && status < 300) {
                            String text = extractTextFromResponse(responseBody);
                            if (text != null && !text.isEmpty()) {
                                JSObject ret = new JSObject();
                                ret.put("text", text);
                                call.resolve(ret);
                                return;
                            }
                            lastError = "ИИ вернул пустой ответ. Попробуйте более чёткое фото.";
                            break;
                        } else if (status == 403 || (status == 400 && responseBody.contains("API_KEY_INVALID"))) {
                            call.reject("Ошибка доступа к Gemini API (проверьте GEMINI_API_KEY в GitHub Secrets).");
                            return;
                        } else if (status == 400 && includeThinking && responseBody.toLowerCase().contains("thinking")) {
                            includeThinking = false;
                            continue;
                        } else if (status == 429) {
                            lastError = "Превышен лимит запросов к Gemini API. Повторите чуть позже.";
                            break;
                        } else if (status == 503 || status == 404 || status == 400) {
                            lastError = "Сервис Gemini временно недоступен (" + status + ").";
                            break;
                        } else {
                            lastError = "Ошибка Gemini API (" + status + ").";
                            break;
                        }
                    } catch (Exception ex) {
                        lastError = "Ошибка соединения с Gemini API: " + ex.getMessage();
                        break;
                    } finally {
                        if (conn != null) {
                            conn.disconnect();
                        }
                    }
                }
            }
            call.reject(lastError);
        });
    }

    private static String extractTextFromResponse(String rawJson) {
        try {
            JSONObject root = new JSONObject(rawJson);
            JSONArray candidates = root.optJSONArray("candidates");
            if (candidates == null || candidates.length() == 0) {
                return null;
            }
            JSONObject content = candidates.getJSONObject(0).optJSONObject("content");
            if (content == null) {
                return null;
            }
            JSONArray parts = content.optJSONArray("parts");
            if (parts == null) {
                return null;
            }
            String fallback = null;
            for (int i = 0; i < parts.length(); i++) {
                JSONObject part = parts.optJSONObject(i);
                if (part == null) continue;
                String text = part.optString("text", "").trim();
                if (text.isEmpty()) continue;
                if (!part.optBoolean("thought", false)) {
                    return text;
                }
                fallback = text;
            }
            return fallback;
        } catch (Exception ignored) {
            return null;
        }
    }

    private static String readStream(InputStream stream) throws Exception {
        if (stream == null) return "";
        StringBuilder sb = new StringBuilder();
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                sb.append(line);
            }
        }
        return sb.toString();
    }
}
`;

const mainActivityJava = `package com.lab18650.app;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(GeminiVisionPlugin.class);
        super.onCreate(savedInstanceState);
    }
}
`;

fs.writeFileSync(path.join(pkgDir, 'GeminiSecretConfig.java'), secretConfigJava);
fs.writeFileSync(path.join(pkgDir, 'GeminiVisionPlugin.java'), pluginJava);
fs.writeFileSync(path.join(pkgDir, 'MainActivity.java'), mainActivityJava);

const manifestPath = path.resolve('android/app/src/main/AndroidManifest.xml');
if (fs.existsSync(manifestPath)) {
  let manifest = fs.readFileSync(manifestPath, 'utf8');
  for (const permName of [
    'android.permission.INTERNET',
    'android.permission.CAMERA',
  ]) {
    if (!manifest.includes(permName)) {
      manifest = manifest.replace(
        '<application',
        `<uses-permission android:name="${permName}" />\n    <application`
      );
    }
  }
  fs.writeFileSync(manifestPath, manifest);
}

const buildRunNumber = Number(process.env.BUILD_RUN_NUMBER || '');
const appGradlePath = path.resolve('android/app/build.gradle');
if (Number.isInteger(buildRunNumber) && buildRunNumber > 0 && fs.existsSync(appGradlePath)) {
  let gradle = fs.readFileSync(appGradlePath, 'utf8');
  gradle = gradle.replace(/versionCode\s+\d+/, `versionCode ${buildRunNumber}`);
  gradle = gradle.replace(/versionName\s+"[^"]*"/, `versionName "1.0.${buildRunNumber}"`);
  fs.writeFileSync(appGradlePath, gradle);
}

console.log(
  `Configured Android GeminiVisionPlugin (API key configured: ${apiKey.length > 0})`
);
