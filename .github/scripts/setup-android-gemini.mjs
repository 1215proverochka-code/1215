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
import java.net.SocketTimeoutException;
import java.net.URL;
import java.net.UnknownHostException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONArray;
import org.json.JSONObject;

@CapacitorPlugin(name = "GeminiVision")
public class GeminiVisionPlugin extends Plugin {

    private static final ExecutorService EXECUTOR = Executors.newCachedThreadPool();
    private static final int MAX_ROUNDS = 2;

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
        String rawMime = safeString(call, "mimeType", "image/jpeg").toLowerCase(Locale.ROOT);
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
                if (!m.isEmpty() && !models.contains(m)) {
                    models.add(m);
                }
            }
        }
        if (models.isEmpty()) {
            models.add("gemini-3.1-flash-lite");
            models.add("gemini-4-hydrogen");
        }

        EXECUTOR.execute(() -> {
            String lastError = "Ошибка ИИ-распознавания фото.";
            int lastStatus = 0;
            int dnsFailureCount = 0;
            Set<String> disabledModels = new HashSet<>();

            for (int round = 0; round < MAX_ROUNDS; round++) {
                if (round > 0) {
                    try {
                        Thread.sleep(750L);
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        break;
                    }
                }

                boolean triedAnyModelInRound = false;
                for (int i = 0; i < models.size(); i++) {
                    String model = models.get(i);
                    if (disabledModels.contains(model)) {
                        continue;
                    }
                    triedAnyModelInRound = true;

                    boolean useThinking = model.startsWith("gemini-4");
                    boolean useJsonMime = true;

                    for (int cfgAttempt = 0; cfgAttempt < 2; cfgAttempt++) {
                        HttpURLConnection conn = null;
                        try {
                            if (i > 0 && cfgAttempt == 0) {
                                Thread.sleep(350L);
                            }
                            URL url = new URL(
                                "https://generativelanguage.googleapis.com/v1beta/models/"
                                    + model
                                    + ":generateContent"
                            );
                            conn = (HttpURLConnection) url.openConnection();
                            conn.setRequestMethod("POST");
                            conn.setConnectTimeout(10000);
                            conn.setReadTimeout(18000);
                            conn.setDoOutput(true);
                            conn.setRequestProperty("Content-Type", "application/json; charset=UTF-8");
                            conn.setRequestProperty("Accept", "application/json");
                            conn.setRequestProperty("User-Agent", "aistudio-build");
                            conn.setRequestProperty("x-goog-api-key", apiKey);

                            JSONObject inlineData = new JSONObject();
                            inlineData.put("mimeType", mimeType);
                            inlineData.put("data", imageBase64);

                            JSONObject imagePart = new JSONObject();
                            imagePart.put("inlineData", inlineData);

                            JSONObject textPart = new JSONObject();
                            textPart.put("text", prompt);

                            JSONArray parts = new JSONArray();
                            parts.put(imagePart);
                            parts.put(textPart);

                            JSONObject content = new JSONObject();
                            content.put("parts", parts);

                            JSONArray contents = new JSONArray();
                            contents.put(content);

                            JSONObject payload = new JSONObject();
                            payload.put("contents", contents);

                            if (useJsonMime || useThinking) {
                                JSONObject generationConfig = new JSONObject();
                                if (useJsonMime) {
                                    generationConfig.put("responseMimeType", "application/json");
                                }
                                if (useThinking) {
                                    JSONObject thinkingConfig = new JSONObject();
                                    thinkingConfig.put("thinkingLevel", "LOW");
                                    generationConfig.put("thinkingConfig", thinkingConfig);
                                }
                                payload.put("generationConfig", generationConfig);
                            }

                            byte[] bodyBytes = payload.toString().getBytes(StandardCharsets.UTF_8);
                            try (OutputStream os = conn.getOutputStream()) {
                                os.write(bodyBytes);
                            }

                            int status = conn.getResponseCode();
                            lastStatus = status;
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
                            }

                            String upperBody = responseBody.toUpperCase(Locale.ROOT);
                            String apiMsg = extractApiErrorMessage(responseBody);

                            if (status == 403
                                || upperBody.contains("API_KEY_INVALID")
                                || upperBody.contains("API KEY NOT VALID")
                                || upperBody.contains("PERMISSION_DENIED")) {
                                call.reject("Ошибка доступа к Gemini API (" + status + "): проверьте GEMINI_API_KEY в GitHub Secrets.");
                                return;
                            }

                            if (status == 400 && cfgAttempt == 0) {
                                String lowerBody = responseBody.toLowerCase(Locale.ROOT);
                                if (lowerBody.contains("thinking") && useThinking) {
                                    useThinking = false;
                                    continue;
                                }
                                if (lowerBody.contains("responsemimetype") || lowerBody.contains("generationconfig")) {
                                    useThinking = false;
                                    useJsonMime = false;
                                    continue;
                                }
                            }

                            if (status == 404 || upperBody.contains("NOT_FOUND")) {
                                disabledModels.add(model);
                                lastError = "Модель Gemini недоступна (404)" + (apiMsg.isEmpty() ? "." : ": " + apiMsg);
                                break;
                            }

                            if (status == 400) {
                                disabledModels.add(model);
                                lastError = "Некорректный запрос к Gemini API (400)" + (apiMsg.isEmpty() ? "." : ": " + apiMsg);
                                break;
                            }

                            if (status == 429 || upperBody.contains("RESOURCE_EXHAUSTED")) {
                                lastError = "Превышен лимит запросов к Gemini API (429). Повторите чуть позже или используйте локальный OCR.";
                                break;
                            }

                            if (status == 503 || status == 502 || status == 504 || status == 500 || status == 408) {
                                lastError = "Серверы Gemini временно перегружены (" + status + "). Нажмите «Повторить ИИ-скан» через пару секунд или выберите локальный OCR.";
                                break;
                            }

                            lastError = "Ошибка Gemini API (" + status + ")" + (apiMsg.isEmpty() ? "." : ": " + apiMsg);
                            break;
                        } catch (InterruptedException ie) {
                            Thread.currentThread().interrupt();
                            call.reject("Распознавание прервано.");
                            return;
                        } catch (UnknownHostException uhe) {
                            dnsFailureCount++;
                            lastError = "Нет связи с Gemini API: телефон не может подключиться к generativelanguage.googleapis.com (проверьте интернет, DNS или VPN). Вы можете использовать локальный OCR ниже.";
                            if (dnsFailureCount >= 2) {
                                call.reject(lastError);
                                return;
                            }
                            break;
                        } catch (SocketTimeoutException ste) {
                            lastError = "Превышено время ожидания ответа от Gemini API. Нажмите «Повторить ИИ-скан» или выберите локальный OCR.";
                            break;
                        } catch (Exception ex) {
                            String exMsg = ex.getMessage() == null ? "сбой сети" : ex.getMessage();
                            lastError = "Ошибка соединения с Gemini API: " + exMsg;
                            break;
                        } finally {
                            if (conn != null) {
                                conn.disconnect();
                            }
                        }
                    }
                }

                if (!triedAnyModelInRound) {
                    break;
                }
            }

            if (lastStatus == 404 && disabledModels.size() >= models.size()) {
                call.reject("Указанные модели Gemini недоступны для вашего API-ключа (404).");
                return;
            }
            call.reject(lastError);
        });
    }

    private static String extractApiErrorMessage(String rawJson) {
        if (rawJson == null || rawJson.isEmpty()) return "";
        try {
            JSONObject root = new JSONObject(rawJson);
            JSONObject err = root.optJSONObject("error");
            if (err == null) return "";
            String msg = err.optString("message", "").trim();
            if (msg.length() > 140) {
                msg = msg.substring(0, 140) + "...";
            }
            return msg;
        } catch (Exception ignored) {
            return "";
        }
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
            StringBuilder nonThought = new StringBuilder();
            String fallback = null;
            for (int i = 0; i < parts.length(); i++) {
                JSONObject part = parts.optJSONObject(i);
                if (part == null) continue;
                String text = part.optString("text", "").trim();
                if (text.isEmpty()) continue;
                if (!part.optBoolean("thought", false)) {
                    if (nonThought.length() > 0) nonThought.append("\\n");
                    nonThought.append(text);
                } else if (fallback == null) {
                    fallback = text;
                }
            }
            if (nonThought.length() > 0) {
                return nonThought.toString();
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
    'android.permission.ACCESS_NETWORK_STATE',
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
