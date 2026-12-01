// Candidate API base URLs in order of preference
const CANDIDATE_URLS = [
  '/api',                     // 1. Vite proxy (same-origin, no CORS, avoids Windows ::1 IPv6 issues)
  'http://127.0.0.1:8000',    // 2. Direct IPv4 loopback
  'http://localhost:8000'     // 3. Standard localhost fallback
];

let activeBaseUrl = null;

async function getWorkingBaseUrl() {
  if (activeBaseUrl) return activeBaseUrl;

  for (const url of CANDIDATE_URLS) {
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 1200);
      const res = await fetch(`${url}/health`, { signal: controller.signal });
      clearTimeout(timeoutId);
      if (res.ok) {
        activeBaseUrl = url;
        return activeBaseUrl;
      }
    } catch (e) {
      // try next
    }
  }

  // Fallback to /api or 127.0.0.1:8000 if health check failed to respond in time
  return '/api';
}

async function apiRequest(path, options = {}) {
  // Try with active or detected base URL
  const baseUrl = await getWorkingBaseUrl();
  const fullUrl = `${baseUrl}${path}`;

  try {
    const res = await fetch(fullUrl, options);
    if (!res.ok) {
      // If Vite proxy returned 500/502/504 because proxy target is unreachable, try direct 127.0.0.1:8000
      if (baseUrl === '/api' && res.status >= 500) {
        try {
          const directRes = await fetch(`http://127.0.0.1:8000${path}`, options);
          if (directRes.ok) {
            activeBaseUrl = 'http://127.0.0.1:8000';
            return await directRes.json();
          }
        } catch (e) {
          // Direct also failed
        }
      }

      let errDetail = 'Request failed';
      try {
        const errJson = await res.json();
        errDetail = errJson.detail || JSON.stringify(errJson);
      } catch (e) {
        errDetail = `HTTP ${res.status}: ${res.statusText}`;
      }
      throw new Error(errDetail);
    }
    return await res.json();
  } catch (err) {
    // If the active URL failed with network error, try direct 127.0.0.1:8000
    if (baseUrl !== 'http://127.0.0.1:8000' && (err.name === 'TypeError' || err.message.includes('fetch'))) {
      try {
        activeBaseUrl = 'http://127.0.0.1:8000';
        const fallbackRes = await fetch(`http://127.0.0.1:8000${path}`, options);
        if (fallbackRes.ok) return await fallbackRes.json();
      } catch (fallbackErr) {
        // continue to throw helpful error
      }
    }

    if (err.message.includes('fetch') || err.name === 'TypeError' || err.message.includes('500') || err.message.includes('504') || err.message.includes('502')) {
      throw new Error(
        'Backend server is unreachable. Please verify that the FastAPI backend is running on http://127.0.0.1:8000 (cd gut-health-prediction && python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000).'
      );
    }
    throw err;
  }
}

export async function checkBackendHealth() {
  try {
    const data = await apiRequest('/health');
    return { status: data.status || 'online', data };
  } catch (err) {
    activeBaseUrl = null; // reset to re-probe
    return { status: 'offline', error: err.message };
  }
}

export async function fetchModelInfo() {
  return await apiRequest('/model-info');
}

export async function fetchSampleOptions() {
  return await apiRequest('/sample-options');
}

export async function predictSample(index = 0) {
  return await apiRequest('/predict-sample', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ index }),
  });
}

export async function predictCustom(payload) {
  return await apiRequest('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export async function uploadMicrobiomeCSV(file) {
  const formData = new FormData();
  formData.append('file', file);
  return await apiRequest('/upload-microbiome-csv', {
    method: 'POST',
    body: formData,
  });
}

export async function extractMicrobiomeReport(file) {
  const formData = new FormData();
  formData.append('file', file);
  return await apiRequest('/extract-microbiome-report', {
    method: 'POST',
    body: formData,
  });
}

export async function fetchSampleMicrobiomeReports() {
  return await apiRequest('/sample-microbiome-reports');
}

export async function loadSampleMicrobiomeReport(reportId) {
  return await apiRequest(`/sample-microbiome-reports/${reportId}`);
}

export function getSampleReportFileUrl(filename) {
  return `http://127.0.0.1:8000/sample-report-file/${filename}`;
}

export async function fetchEndoscopySamples() {
  return await apiRequest('/endoscopy/samples');
}

export async function analyzeEndoscopy(imageId) {
  return await apiRequest('/endoscopy/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId }),
  });
}

export function getEndoscopyImageUrl(imageId) {
  return `http://127.0.0.1:8000/endoscopy/image/${imageId}`;
}

export function getEndoscopyMaskUrl(imageId) {
  return `http://127.0.0.1:8000/endoscopy/mask/${imageId}`;
}
