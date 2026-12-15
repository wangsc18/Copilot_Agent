"use strict";

const DIMENSIONS = [
  { key: "communication", label: "沟通" },
  { key: "leadership_teamwork", label: "团队协作" },
  { key: "situation_awareness", label: "情景意识" },
  { key: "problem_solving", label: "决策" },
];

const FLAG_OPTIONS = [
  { value: 1, label: "体现" },
  { value: 0, label: "未体现" },
  { value: null, label: "不相关" },
];

const RATING_LABELS = {
  1: "不合格",
  2: "待改进",
  3: "合格",
  4: "良好",
  5: "优秀",
};

const DIRECT_VIDEO_EXTENSIONS = [".mp4", ".m4v", ".webm", ".ogg", ".ogv", ".mov"];
const CONVERTIBLE_VIDEO_EXTENSIONS = [".avi"];
const ALLOWED_EXTENSIONS = [...DIRECT_VIDEO_EXTENSIONS, ...CONVERTIBLE_VIDEO_EXTENSIONS];
const REQUIRED_SESSION_FILES = [
  "manifest.json",
  "session_summary.json",
  "session_setup_snapshot.json",
  "instructor_marks.jsonl",
  "checksums.sha256",
];
const ALIGNMENT_MIN_SECOND_ANCHOR_SPAN_SECONDS = 30;
const AUDIO_DRIFT_SEEK_SECONDS = 0.18;
const IMPORT_JOB_POLL_MS = 750;

const state = {
  projects: [],
  project: null,
  selectedFile: null,
  draftStart: null,
  draftEnd: null,
  editingAnnotationId: null,
  flags: defaultFlags(),
  timelinePointer: null,
  projectRequestToken: 0,
  annotationDirty: false,
  scoringDirty: false,
  uploadInProgress: false,
  projectLoading: false,
  annotationSaving: false,
  scoringSaving: false,
  annotationBaseline: "",
  createMode: "video",
  selectedSessionBundle: null,
  sessionImporting: false,
  importCapabilities: null,
  importJobToken: 0,
  selectedSourceEventId: null,
  draftSourceEventId: null,
  alignmentDraft: [],
  alignmentSaving: false,
  audioEnabled: false,
  audioReady: false,
  audioTiming: null,
  audioPlayBlocked: false,
  videoMutedBeforeSessionAudio: false,
  localSessionSelection: null,
  localSessionPicking: false,
  projectTitleSaving: false,
  projectTitleSavePromise: null,
  participantMetadataDirty: false,
  participantMetadataSaving: false,
  participantMetadataBaseline: "",
  videoStatusTimer: null,
};

const dom = {};

if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", initialise);
}

function initialise() {
  const ids = [
    "projectTitle", "dropZone", "dropZoneTitle", "videoFile", "uploadButton",
    "videoModeTab", "sessionModeTab", "videoUploadPane", "sessionUploadPane",
    "sessionFolderPicker", "sessionFolder", "sessionFolderTitle", "sessionBundleSummary",
    "sessionVideoCandidateField", "sessionVideoCandidate", "sessionExternalVideoPicker",
    "sessionExternalVideo", "attachSession", "attachSessionFolder",
    "uploadProgress", "uploadProgressBar", "uploadProgressText", "uploadProgressPercent",
    "refreshProjects", "projectList", "emptyState", "workspace", "saveState",
    "activeProjectTitle", "activeProjectMeta", "exportJson", "exportCsv", "videoPlayer",
    "videoMessage", "backButton", "playButton", "currentTime", "totalTime", "playbackRate",
    "timeline", "timelineAnnotations", "draftRange", "playhead", "timelineQuarter",
    "timelineHalf", "timelineThreeQuarter", "timelineEnd", "setStart", "setEnd",
    "draftStart", "draftEnd", "draftDuration", "clearRange", "annotationFormTitle",
    "cancelEdit", "annotationForm", "competencyFlags", "videoEvent", "objectiveEvidence",
    "competencyReasoning", "idealDiscussion", "annotationValidation", "saveAnnotation",
    "annotationCount", "annotationSort", "annotationList", "scoringForm", "instructorName",
    "dimensionScores", "overallComment", "toastRegion", "forwardButton", "sessionAudio",
    "audioToggle", "audioStatus", "sourceEventsStatus", "sourceEventTrack",
    "sourceEventSelection", "sourceEventSelectionTitle", "sourceEventSelectionMeta",
    "useSourceEventInterval", "alignmentPanel", "alignmentStatus", "alignmentSessionTime",
    "alignmentMediaTime", "addAlignmentAnchor", "syncMarkerSuggestions", "alignmentAnchors",
    "alignmentWarning", "resetAlignment", "confirmAlignment", "sourceEventReference",
    "sourceEventReferenceLabel", "clearSourceEventReference",
    "participantMetadataForm", "participantId", "trainingStage", "experienceLevel",
    "instructorId", "crewRole", "saveParticipantMetadata",
  ];
  for (const id of ids) dom[id] = document.getElementById(id);
  buildProjectTitleControl();
  buildLinkedSessionControl();

  if (window.location.protocol === "file:") {
    showLocalFileStartupMessage();
    return;
  }

  buildCompetencyControls();
  buildScoringControls();
  bindUploadEvents();
  bindProjectTitleEvents();
  bindParticipantMetadataEvents();
  bindPlayerEvents();
  bindTimelineEvents();
  bindSourceSessionEvents();
  bindFormEvents();
  bindKeyboardShortcuts();

  dom.refreshProjects.addEventListener("click", () => loadProjects());
  window.addEventListener("beforeunload", (event) => {
    if (!hasUnsavedWork() && !state.uploadInProgress && !state.projectTitleSaving) return;
    event.preventDefault();
    event.returnValue = "";
  });
  loadImportCapabilities();
  loadProjects();
}

function defaultFlags() {
  return Object.fromEntries(DIMENSIONS.map(({ key }) => [key, null]));
}

function normaliseParticipantMetadata(metadata = {}) {
  const clean = (key) => typeof metadata?.[key] === "string"
    ? metadata[key].trim()
    : "";
  return {
    participant_id: clean("participant_id"),
    training_stage: clean("training_stage"),
    experience_level: clean("experience_level"),
    instructor_id: clean("instructor_id"),
    crew_role: clean("crew_role"),
  };
}

function buildProjectTitleControl() {
  const heading = dom.activeProjectTitle;
  const input = document.createElement('input');
  input.id = heading.id;
  input.className = 'active-project-title';
  input.type = 'text';
  input.maxLength = 120;
  input.autocomplete = 'off';
  input.spellcheck = false;
  input.setAttribute('aria-label', '当前项目名称');
  input.title = '编辑项目名称；Enter 保存，Escape 还原';
  heading.replaceWith(input);
  dom.activeProjectTitle = input;
}

function buildLinkedSessionControl() {
  const button = dom.sessionFolderPicker.cloneNode(true);
  button.id = 'localSessionPicker';
  button.classList.add('linked-session-picker');
  const title = button.querySelector('strong');
  const detail = button.querySelector('small');
  title.id = 'localSessionTitle';
  title.textContent = '原地打开 Session';
  detail.textContent = '源视频、WAV 与采集数据不复制';
  const divider = document.createElement('div');
  divider.className = 'session-mode-divider';
  divider.textContent = '或者上传副本';
  dom.sessionUploadPane.insertBefore(divider, dom.sessionFolderPicker);
  dom.sessionUploadPane.insertBefore(button, divider);
  dom.localSessionPicker = button;
  dom.localSessionTitle = title;
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (options.body && typeof options.body !== "string") {
    headers.set("Content-Type", "application/json");
    options = { ...options, body: JSON.stringify(options.body) };
  }
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    let message = `请求失败（${response.status}）`;
    try {
      const payload = await response.json();
      message = payload?.error?.message || message;
    } catch (_error) {
      // The HTTP status remains a useful fallback.
    }
    throw new Error(message);
  }
  if (response.status === 204) return null;
  return response.json();
}

async function loadProjects(selectId = null) {
  dom.projectList.innerHTML = '<div class="project-list-empty">正在读取项目…</div>';
  try {
    state.projects = await api("/api/projects");
    renderProjectList();
    const targetId = selectId || (!state.project ? state.projects[0]?.id : null);
    if (targetId) {
      await selectProject(targetId);
    }
  } catch (error) {
    dom.projectList.innerHTML = '<div class="project-list-empty">项目列表读取失败</div>';
    toast(error.message, "error");
  }
}

function renderProjectList() {
  dom.projectList.replaceChildren();
  if (!state.projects.length) {
    const empty = document.createElement("div");
    empty.className = "project-list-empty";
    empty.textContent = "尚无标注项目。上传第一个视频后，项目会保存在这里。";
    dom.projectList.append(empty);
    return;
  }

  for (const project of state.projects) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "project-item";
    const active = state.project?.project?.id === project.id;
    if (active) {
      button.classList.add("active");
      button.setAttribute("aria-current", "true");
    }
    button.disabled = state.projectLoading;

    const title = document.createElement("strong");
    title.textContent = project.title;
    const meta = document.createElement("div");
    meta.className = "project-item-meta";
    const date = document.createElement("span");
    date.textContent = shortDate(project.updated_at);
    const count = document.createElement("span");
    count.className = "project-item-count";
    count.textContent = `${project.annotation_count} 段`;
    meta.append(date, count);
    button.append(title, meta);
    button.addEventListener("click", () => selectProject(project.id));
    dom.projectList.append(button);
  }
}

async function selectProject(projectId) {
  if (!projectId || state.project?.project?.id === projectId) return;
  if (state.projectTitleSavePromise) {
    await state.projectTitleSavePromise;
  }
  if (
    state.projectLoading ||
    state.annotationSaving ||
    state.scoringSaving ||
    state.participantMetadataSaving ||
    state.uploadInProgress
  ) {
    toast("当前操作完成后再切换项目", "error");
    return;
  }
  if (state.project && hasUnsavedWork()) {
    const confirmed = window.confirm("当前项目有未保存的修改，确认切换项目并放弃这些修改吗？");
    if (!confirmed) return;
  }
  const requestToken = ++state.projectRequestToken;
  if (state.videoStatusTimer !== null) {
    clearTimeout(state.videoStatusTimer);
    state.videoStatusTimer = null;
  }
  state.projectLoading = true;
  stopSessionAudio({ restoreVideoAudio: true });
  setWorkspaceBusy(true);
  setSaveState("正在加载", true);
  try {
    const project = await api(`/api/projects/${projectId}`);
    if (requestToken !== state.projectRequestToken) return;
    state.project = project;
    state.draftStart = null;
    state.draftEnd = null;
    state.editingAnnotationId = null;
    state.selectedSourceEventId = null;
    state.draftSourceEventId = null;
    state.alignmentDraft = cloneAlignmentAnchors(sourceSessionFromRecord(project)?.alignment?.anchors);
    state.flags = defaultFlags();
    state.annotationDirty = false;
    state.scoringDirty = false;
    state.participantMetadataDirty = false;
    dom.emptyState.hidden = true;
    dom.workspace.hidden = false;
    dom.videoPlayer.pause();
    const playback = videoPlaybackState(project);
    const messageTitle = dom.videoMessage.querySelector("strong");
    const messageDetail = dom.videoMessage.querySelector("span");
    dom.videoMessage.hidden = playback.playable;
    messageTitle.textContent = playback.title;
    messageDetail.textContent = playback.detail;
    dom.playButton.disabled = !playback.playable;
    dom.backButton.disabled = !playback.playable;
    dom.forwardButton.disabled = !playback.playable;
    if (playback.playable) {
      dom.videoPlayer.src = `/api/projects/${projectId}/video`;
    } else {
      dom.videoPlayer.removeAttribute("src");
    }
    dom.videoPlayer.load();
    state.projectLoading = false;
    setWorkspaceBusy(false);
    resetAnnotationForm({ keepRange: false });
    renderWorkspace();
    await prepareSessionAudio(projectId, requestToken);
    scheduleVideoStatusRefresh(projectId, requestToken);
    renderProjectList();
    setSaveState("已保存");
  } catch (error) {
    if (requestToken !== state.projectRequestToken) return;
    state.projectLoading = false;
    setWorkspaceBusy(false);
    setSaveState("加载失败");
    toast(error.message, "error");
  }
}

function setWorkspaceBusy(busy) {
  dom.workspace.inert = busy;
  dom.workspace.setAttribute("aria-busy", busy ? "true" : "false");
  dom.workspace.classList.toggle("loading", busy);
  renderProjectList();
}

function renderWorkspace() {
  if (!state.project) return;
  renderProjectDetails();
  renderParticipantMetadata();
  renderTimelineScale();
  renderTimelineAnnotations();
  renderSourceSession();
  renderDraftRange();
  renderAnnotations();
  renderScoring();
  renderPlaybackPosition();
}

function renderProjectDetails() {
  if (!state.project) return;
  const project = state.project.project;
  const video = project.video;
  if (document.activeElement !== dom.activeProjectTitle) {
    dom.activeProjectTitle.value = project.title;
  }
  dom.activeProjectTitle.dataset.savedTitle = project.title;
  dom.activeProjectMeta.textContent = [
    video.original_name,
    formatBytes(video.size_bytes),
    video.duration_seconds ? formatTime(video.duration_seconds, false) : "读取时长中",
    sourceSession()?.session_id ? `Session ${sourceSession().session_id}` : "Media timeline",
  ].join("  ·  ");
  dom.exportJson.href = `/api/projects/${project.id}/export.json`;
  dom.exportCsv.href = `/api/projects/${project.id}/export.csv`;
}

function participantMetadataFromForm() {
  return normaliseParticipantMetadata({
    participant_id: dom.participantId.value,
    training_stage: dom.trainingStage.value,
    experience_level: dom.experienceLevel.value,
    instructor_id: dom.instructorId.value,
    crew_role: dom.crewRole.value,
  });
}

function participantMetadataSnapshot() {
  return JSON.stringify(participantMetadataFromForm());
}

function renderParticipantMetadata() {
  const metadata = normaliseParticipantMetadata(
    state.project?.project?.participant_metadata,
  );
  dom.participantId.value = metadata.participant_id;
  dom.trainingStage.value = metadata.training_stage;
  dom.experienceLevel.value = metadata.experience_level;
  dom.instructorId.value = metadata.instructor_id;
  dom.crewRole.value = metadata.crew_role;
  state.participantMetadataBaseline = participantMetadataSnapshot();
  state.participantMetadataDirty = false;
  updateParticipantMetadataButton();
}

function bindParticipantMetadataEvents() {
  dom.participantMetadataForm.addEventListener("submit", saveParticipantMetadata);
  dom.participantMetadataForm.addEventListener("input", () => {
    state.participantMetadataDirty =
      participantMetadataSnapshot() !== state.participantMetadataBaseline;
    updateParticipantMetadataButton();
    updateDirtySaveState();
  });
}

async function saveParticipantMetadata(event) {
  event.preventDefault();
  if (
    !state.project ||
    state.projectLoading ||
    state.participantMetadataSaving ||
    state.annotationSaving ||
    state.scoringSaving
  ) return;

  const projectId = state.project.project.id;
  const participantMetadata = participantMetadataFromForm();
  state.participantMetadataSaving = true;
  setParticipantMetadataFormDisabled(true);
  setSaveState("保存中", true);
  try {
    const updated = await api(`/api/projects/${projectId}`, {
      method: "PATCH",
      body: { participant_metadata: participantMetadata },
    });
    if (state.project?.project?.id !== projectId) {
      toast("被试信息已保存到原项目");
      return;
    }
    state.project.project.participant_metadata =
      updated.project.participant_metadata;
    state.project.project.updated_at = updated.project.updated_at;
    state.project.schema_version = updated.schema_version;
    renderParticipantMetadata();
    setSaveState("已保存");
    toast("被试信息已保存");
    refreshProjectSummaries();
  } catch (error) {
    if (state.project?.project?.id === projectId) setSaveState("保存失败");
    toast(error.message, "error");
  } finally {
    state.participantMetadataSaving = false;
    if (state.project?.project?.id === projectId) {
      setParticipantMetadataFormDisabled(false);
      updateDirtySaveState();
    }
  }
}

function setParticipantMetadataFormDisabled(disabled) {
  for (const control of dom.participantMetadataForm.querySelectorAll("input")) {
    control.disabled = disabled;
  }
  updateParticipantMetadataButton();
}

function updateParticipantMetadataButton() {
  dom.saveParticipantMetadata.disabled =
    state.projectLoading ||
    state.participantMetadataSaving ||
    !state.participantMetadataDirty;
}

function bindProjectTitleEvents() {
  dom.activeProjectTitle.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      dom.activeProjectTitle.blur();
    } else if (event.key === 'Escape') {
      event.preventDefault();
      dom.activeProjectTitle.value = dom.activeProjectTitle.dataset.savedTitle || '';
      dom.activeProjectTitle.blur();
    }
  });
  dom.activeProjectTitle.addEventListener('change', () => {
    const pending = saveActiveProjectTitle();
    state.projectTitleSavePromise = pending;
    pending.finally(() => {
      if (state.projectTitleSavePromise === pending) {
        state.projectTitleSavePromise = null;
      }
    });
  });
}

async function saveActiveProjectTitle() {
  if (!state.project || state.projectTitleSaving) return;
  const projectId = state.project.project.id;
  const previousTitle = state.project.project.title;
  const nextTitle = dom.activeProjectTitle.value.trim();
  if (nextTitle === previousTitle) {
    dom.activeProjectTitle.value = previousTitle;
    return;
  }
  if (!nextTitle) {
    dom.activeProjectTitle.value = previousTitle;
    toast('项目名称不能为空', 'error');
    return;
  }
  state.projectTitleSaving = true;
  dom.activeProjectTitle.disabled = true;
  try {
    const updated = await api(`/api/projects/${projectId}`, {
      method: 'PATCH', body: { title: nextTitle },
    });
    if (state.project?.project?.id === projectId) {
      state.project = updated;
      renderProjectDetails();
    }
    await refreshProjectSummaries();
    toast('项目名称已更新');
  } catch (error) {
    if (state.project?.project?.id === projectId) {
      dom.activeProjectTitle.value = previousTitle;
      dom.activeProjectTitle.dataset.savedTitle = previousTitle;
    }
    toast(error.message, 'error');
  } finally {
    state.projectTitleSaving = false;
    if (state.project?.project?.id === projectId) dom.activeProjectTitle.disabled = false;
  }
}

function showLocalFileStartupMessage() {
  const message = "此页面不能直接打开。请关闭当前页面，双击项目根目录中的 start.bat。";
  dom.dropZoneTitle.textContent = "请通过 start.bat 启动";
  dom.dropZone.setAttribute("aria-disabled", "true");
  dom.dropZone.classList.add("unavailable");
  dom.uploadButton.textContent = "本地服务尚未启动";

  dom.dropZone.addEventListener("click", () => toast(message, "error"));
  document.addEventListener("dragover", (event) => {
    if (isFileDrag(event.dataTransfer)) event.preventDefault();
  });
  document.addEventListener("drop", (event) => {
    if (!isFileDrag(event.dataTransfer)) return;
    event.preventDefault();
    toast(message, "error");
  });
  toast(message, "error");
}

function isFileDrag(dataTransfer) {
  if (!dataTransfer) return false;
  const files = Array.from(dataTransfer.files || []);
  if (files.length > 0) return true;
  const items = Array.from(dataTransfer.items || []);
  if (items.some((item) => item && item.kind === "file")) return true;
  return Array.from(dataTransfer.types || [])
    .some((type) => String(type).toLowerCase() === "files");
}

function extractDroppedFile(dataTransfer) {
  if (!dataTransfer) return null;
  for (const item of Array.from(dataTransfer.items || [])) {
    if (!item || item.kind !== "file" || typeof item.getAsFile !== "function") continue;
    const file = item.getAsFile();
    if (file) return file;
  }
  return Array.from(dataTransfer.files || [])[0] || null;
}

function prepareFileDrop(event) {
  event.preventDefault();
  event.stopPropagation();
  if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
}

function resolveCreateProjectTitle(explicitTitle, createMode, sessionBundle) {
  const explicit = typeof explicitTitle === 'string' ? explicitTitle.trim() : '';
  if (explicit) return explicit;
  if (createMode !== 'session') return '';
  return typeof sessionBundle?.folderName === 'string'
    ? sessionBundle.folderName.trim()
    : '';
}

function videoPlaybackState(record) {
  const status = record?.project?.video?.status || "ready";
  const processing = record?.project?.storage_mode === "linked_session"
    ? record?.source_session?.video?.processing
    : null;
  const sourceManaged = status === "source_processing" || status === "source_failed";
  const failed = status === "failed" || status === "source_failed" ||
    (sourceManaged && processing?.status === "failed");
  const pending = status === "source_processing" || status === "queued" ||
    status === "running" || (sourceManaged && processing?.status === "pending");
  if (failed) {
    const rawError = processing?.error;
    const detail = typeof rawError === "string"
      ? rawError
      : rawError?.message || rawError?.detail || rawError?.code || "Unknown error";
    return {
      state: "failed",
      playable: false,
      title: "视频处理失败",
      detail: `原始录像已保留，可使用 FFmpeg 重新转换。${detail}`,
    };
  }
  if (pending) {
    return {
      state: "pending",
      playable: false,
      title: "视频正在转码",
      detail: "当前可以先查看 Session 事件与音频；MP4 处理完成后会自动启用播放。",
    };
  }
  return {
    state: "ready",
    playable: true,
    title: "浏览器无法播放此视频",
    detail: "请使用 H.264 MP4，或从保留的原始录像重新转换。",
  };
}

function scheduleVideoStatusRefresh(projectId, requestToken) {
  if (videoPlaybackState(state.project).state !== "pending") return;
  state.videoStatusTimer = setTimeout(async () => {
    state.videoStatusTimer = null;
    if (requestToken !== state.projectRequestToken || state.project?.project?.id !== projectId) {
      return;
    }
    try {
      const updated = await api(`/api/projects/${projectId}`);
      if (requestToken !== state.projectRequestToken || state.project?.project?.id !== projectId) {
        return;
      }
      const previousState = videoPlaybackState(state.project).state;
      const nextState = videoPlaybackState(updated).state;
      state.project = updated;
      if (nextState !== previousState) {
        state.project = null;
        await selectProject(projectId);
        return;
      }
      scheduleVideoStatusRefresh(projectId, requestToken);
    } catch (_error) {
      scheduleVideoStatusRefresh(projectId, requestToken);
    }
  }, 2000);
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    alignmentActionsAllowed,
    computeAlignmentFromAnchors,
    computeAutomaticAlignment,
    extractDroppedFile,
    isFileDrag,
    mapMediaToSessionElapsedUs,
    mapSessionElapsedUsToAudioSeconds,
    mapSessionElapsedUsToMedia,
    normaliseParticipantMetadata,
    parseTimeInput,
    resolveCreateProjectTitle,
    setPlaybackButtonState,
    validateAlignmentAnchors,
    videoPlaybackState,
  };
}

function bindUploadEvents() {
  dom.localSessionPicker.addEventListener('click', pickLinkedSessionFolder);
  dom.videoModeTab.addEventListener("click", () => setCreateMode("video"));
  dom.sessionModeTab.addEventListener("click", () => setCreateMode("session"));
  dom.sessionFolderPicker.addEventListener("click", () => dom.sessionFolder.click());
  dom.sessionFolder.addEventListener("change", () => selectSessionFolder(dom.sessionFolder.files));
  dom.sessionVideoCandidate.addEventListener("change", updateUploadButton);
  dom.sessionExternalVideoPicker.addEventListener("click", () => dom.sessionExternalVideo.click());
  dom.sessionExternalVideo.addEventListener("change", () => {
    if (!state.selectedSessionBundle) return;
    state.selectedSessionBundle.externalVideo = dom.sessionExternalVideo.files?.[0] || null;
    renderSessionBundle();
  });
  dom.dropZone.addEventListener("click", () => dom.videoFile.click());
  dom.dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      dom.videoFile.click();
    }
  });
  dom.videoFile.addEventListener("change", () => selectUploadFile(dom.videoFile.files?.[0]));

  let dragDepth = 0;
  const clearDragState = () => {
    dragDepth = 0;
    dom.dropZone.classList.remove("dragover");
  };

  document.addEventListener("dragover", (event) => {
    if (isFileDrag(event.dataTransfer)) event.preventDefault();
  });
  document.addEventListener("drop", (event) => {
    if (!isFileDrag(event.dataTransfer)) return;
    event.preventDefault();
    clearDragState();
    toast("请将视频拖入左侧的上传区域", "error");
  });

  dom.dropZone.addEventListener("dragenter", (event) => {
    if (!isFileDrag(event.dataTransfer)) return;
    prepareFileDrop(event);
    dragDepth += 1;
    dom.dropZone.classList.add("dragover");
  });
  dom.dropZone.addEventListener("dragover", (event) => {
    if (!isFileDrag(event.dataTransfer)) return;
    prepareFileDrop(event);
    dom.dropZone.classList.add("dragover");
  });
  dom.dropZone.addEventListener("dragleave", (event) => {
    if (!isFileDrag(event.dataTransfer)) return;
    event.preventDefault();
    event.stopPropagation();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dom.dropZone.classList.remove("dragover");
  });
  dom.dropZone.addEventListener("drop", (event) => {
    prepareFileDrop(event);
    clearDragState();
    const file = extractDroppedFile(event.dataTransfer);
    if (!file) {
      toast("未读取到本地文件。请从文件资源管理器拖入已下载的视频，或点击此区域选择文件。", "error");
      return;
    }
    selectUploadFile(file);
  });
  window.addEventListener("blur", clearDragState);
  dom.uploadButton.addEventListener("click", uploadVideo);
}

function selectUploadFile(file) {
  if (state.uploadInProgress) return;
  if (!file) return;
  const lowerName = file.name.toLowerCase();
  if (!ALLOWED_EXTENSIONS.some((extension) => lowerName.endsWith(extension))) {
    clearSelectedUpload();
    toast("请选择 MP4、WebM、MOV、OGG、M4V 或 AVI 视频文件", "error");
    return;
  }
  state.selectedFile = file;
  dom.dropZone.classList.add("has-file");
  dom.dropZoneTitle.textContent = file.name;
  updateUploadButton();
}

function uploadVideo() {
  if (state.createMode === 'session' && state.localSessionSelection) {
    createLinkedSessionProject();
    return;
  }
  const file = selectedVideoForCreate();
  if (!file) return;
  if (file.name.toLowerCase().endsWith(".avi")) {
    uploadAviProject(file);
    return;
  }
  const sessionBundle = state.createMode === "session" ? state.selectedSessionBundle : null;
  if (state.annotationSaving || state.scoringSaving) {
    toast("当前保存完成后再创建项目", "error");
    return;
  }
  state.uploadInProgress = true;
  dom.uploadButton.disabled = true;
  dom.videoFile.disabled = true;
  dom.dropZone.setAttribute("aria-disabled", "true");
  dom.dropZone.classList.add("uploading");
  dom.uploadProgress.hidden = false;
  updateUploadProgress(0, "正在上传视频…");

  const params = new URLSearchParams({
    filename: file.name,
    title: resolveCreateProjectTitle(dom.projectTitle.value, state.createMode, sessionBundle),
  });
  const request = new XMLHttpRequest();
  request.open("POST", `/api/projects?${params.toString()}`);
  request.setRequestHeader("Content-Type", file.type || "application/octet-stream");
  request.upload.addEventListener("progress", (event) => {
    if (!event.lengthComputable) return;
    updateUploadProgress((event.loaded / event.total) * 100, "正在上传视频…");
  });
  request.addEventListener("load", async () => {
    let payload = null;
    try {
      payload = JSON.parse(request.responseText || "null");
    } catch (_error) {
      // Handled by the generic message below.
    }
    if (request.status < 200 || request.status >= 300) {
      const message = payload?.error?.message || `上传失败（${request.status}）`;
      uploadFailed(message);
      return;
    }
    updateUploadProgress(100, "上传完成");
    clearSelectedUpload();
    state.uploadInProgress = false;
    dom.videoFile.disabled = false;
    dom.dropZone.removeAttribute("aria-disabled");
    dom.dropZone.classList.remove("uploading");
    dom.projectTitle.value = "";
    setTimeout(() => {
      dom.uploadProgress.hidden = true;
      dom.uploadButton.disabled = true;
    }, 500);
    if (sessionBundle) {
      try {
        await attachSourceSessionToProject(payload.project.id, sessionBundle, false);
      } catch (error) {
        toast(`视频已创建，但 Session 关联失败：${error.message}`, "error");
      }
    }
    if (hasUnsavedWork()) {
      toast("视频项目已创建；请先保存当前修改，再从左侧打开新项目");
      await loadProjects();
    } else {
      toast("视频项目已创建");
      await loadProjects(payload.project.id);
    }
  });
  request.addEventListener("error", () => uploadFailed("网络连接中断，视频未上传完成"));
  request.addEventListener("abort", () => uploadFailed("视频上传已取消"));
  request.send(file);
}

function uploadFailed(message) {
  state.uploadInProgress = false;
  dom.videoFile.disabled = false;
  dom.sessionFolder.disabled = false;
  dom.dropZone.removeAttribute("aria-disabled");
  dom.dropZone.classList.remove("uploading");
  dom.uploadButton.disabled = false;
  updateUploadProgress(0, "上传失败");
  toast(message, "error");
}

function clearSelectedUpload() {
  state.localSessionSelection = null;
  state.selectedFile = null;
  dom.videoFile.value = "";
  dom.sessionFolder.value = "";
  dom.sessionExternalVideo.value = "";
  state.selectedSessionBundle = null;
  dom.dropZone.classList.remove("has-file");
  dom.dropZoneTitle.textContent = "选择或拖入视频";
  renderSessionBundle();
  renderLocalSessionSelection();
  dom.uploadButton.textContent = "创建标注项目";
  dom.uploadButton.disabled = true;
}

function updateUploadProgress(percent, label) {
  const bounded = Math.max(0, Math.min(100, percent));
  dom.uploadProgressBar.style.width = `${bounded}%`;
  dom.uploadProgressText.textContent = label;
  dom.uploadProgressPercent.textContent = `${Math.round(bounded)}%`;
  dom.uploadProgress.setAttribute("aria-valuenow", String(Math.round(bounded)));
}

async function loadImportCapabilities() {
  try {
    state.importCapabilities = await api('/api/import-capabilities');
  } catch (_error) {
    state.importCapabilities = { available: false, reason: 'capability_check_failed' };
  }
}

async function pickLinkedSessionFolder() {
  if (state.localSessionPicking || state.uploadInProgress) return;
  state.localSessionPicking = true;
  dom.localSessionPicker.disabled = true;
  try {
    const selected = await api('/api/local-session-selections', {
      method: 'POST',
      headers: {'X-CoPilot-Local-Action': '1'},
      body: {},
    });
    if (selected.cancelled) return;
    state.localSessionSelection = selected;
    state.selectedSessionBundle = null;
    dom.sessionFolder.value = '';
    dom.sessionExternalVideo.value = '';
    renderSessionBundle();
    renderLocalSessionSelection();
    updateUploadButton();
  } catch (error) {
    toast(error.message, 'error');
  } finally {
    state.localSessionPicking = false;
    dom.localSessionPicker.disabled = false;
  }
}

function renderLocalSessionSelection() {
  const selected = state.localSessionSelection;
  dom.localSessionTitle.textContent = selected?.folder_name || '原地打开 Session';
  dom.localSessionPicker.classList.toggle('has-selection', Boolean(selected));
}

function setCreateMode(mode) {
  if (!['video', 'session'].includes(mode) || state.uploadInProgress) return;
  state.createMode = mode;
  const sessionMode = mode === 'session';
  dom.videoModeTab.classList.toggle('active', !sessionMode);
  dom.sessionModeTab.classList.toggle('active', sessionMode);
  dom.videoModeTab.setAttribute('aria-selected', String(!sessionMode));
  dom.sessionModeTab.setAttribute('aria-selected', String(sessionMode));
  dom.videoUploadPane.hidden = sessionMode;
  dom.sessionUploadPane.hidden = !sessionMode;
  dom.projectTitle.placeholder = sessionMode
    ? '默认使用 Session 文件夹名'
    : '默认使用视频文件名';
  updateUploadButton();
}

async function selectSessionFolder(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  state.localSessionSelection = null;
  renderLocalSessionSelection();
  try {
    state.selectedSessionBundle = buildSessionBundle(files);
    renderSessionBundle();
  } catch (error) {
    state.selectedSessionBundle = null;
    renderSessionBundle();
    toast(error.message, 'error');
  }
}

function buildSessionBundle(files) {
  const byName = new Map();
  for (const file of files) {
    const basename = String(file.webkitRelativePath || file.name)
      .replaceAll('\\', '/').split('/').pop();
    if (!basename) continue;
    if (byName.has(basename)) throw new Error(`Session 中存在重复文件名：${basename}`);
    byName.set(basename, file);
  }
  const missing = REQUIRED_SESSION_FILES.filter((name) => !byName.has(name));
  if (missing.length) throw new Error(`不是完整的 Adaptive Session，缺少：${missing.join('、')}`);
  const videos = files.filter((file) =>
    ALLOWED_EXTENSIONS.some((extension) => file.name.toLowerCase().endsWith(extension)),
  );
  const relative = String(files[0]?.webkitRelativePath || '');
  return {
    files, byName, videos,
    selectedVideoIndex: videos.length === 1 ? 0 : null,
    externalVideo: null,
    folderName: relative.includes('/') ? relative.split('/')[0] : 'Session',
  };
}

function renderSessionBundle() {
  const bundle = state.selectedSessionBundle;
  dom.sessionVideoCandidate.replaceChildren();
  if (!bundle) {
    dom.sessionFolderTitle.textContent = 'Select an Adaptive Session folder';
    dom.sessionBundleSummary.hidden = true;
    dom.sessionVideoCandidateField.hidden = true;
    dom.sessionExternalVideoPicker.hidden = true;
    updateUploadButton();
    return;
  }
  dom.sessionFolderTitle.textContent = bundle.folderName;
  dom.sessionBundleSummary.hidden = false;
  dom.sessionBundleSummary.textContent = String(bundle.videos.length) + ' video file(s)';
  dom.sessionVideoCandidateField.hidden = bundle.videos.length === 0;
  bundle.videos.forEach((file, index) => {
    const option = document.createElement('option');
    option.value = String(index);
    option.textContent = `${file.name} / ${formatBytes(file.size)}`;
    dom.sessionVideoCandidate.append(option);
  });
  if (bundle.selectedVideoIndex !== null) dom.sessionVideoCandidate.value = String(bundle.selectedVideoIndex);
  dom.sessionExternalVideoPicker.hidden = bundle.videos.length > 0;
  dom.sessionExternalVideoPicker.textContent = bundle.externalVideo
    ? bundle.externalVideo.name : 'Select an external video';
  updateUploadButton();
}

function selectedVideoForCreate() {
  if (state.createMode === 'video') return state.selectedFile;
  const bundle = state.selectedSessionBundle;
  if (!bundle) return null;
  if (bundle.externalVideo) return bundle.externalVideo;
  const index = Number(dom.sessionVideoCandidate.value);
  return Number.isInteger(index) ? bundle.videos[index] || null : null;
}

function updateUploadButton() {
  if (!dom.uploadButton) return;
  const linkedReady = state.createMode === 'session' && Boolean(state.localSessionSelection);
  dom.uploadButton.disabled = (!linkedReady && !selectedVideoForCreate()) || state.uploadInProgress;
  dom.uploadButton.textContent = linkedReady
    ? '原地创建标注项目'
    : state.createMode === 'session' ? '创建并关联 Session' : '创建标注项目';
}

async function createLinkedSessionProject() {
  const selection = state.localSessionSelection;
  if (!selection || state.uploadInProgress) return;
  if (state.annotationSaving || state.scoringSaving || state.projectTitleSaving) {
    toast('当前保存完成后再创建项目', 'error');
    return;
  }

  state.uploadInProgress = true;
  const token = ++state.importJobToken;
  dom.uploadButton.disabled = true;
  dom.uploadProgress.hidden = false;
  updateUploadProgress(5, '正在读取原始 Session…');
  try {
    const payload = await api('/api/linked-session-projects', {
      method: 'POST',
      headers: {'X-CoPilot-Local-Action': '1'},
      body: {
        selection_id: selection.selection_id,
        title: resolveCreateProjectTitle(
          dom.projectTitle.value,
          'session',
          {folderName: selection.folder_name},
        ),
      },
    });
    const projectId = payload.project.project.id;
    if (payload.job) {
      updateUploadProgress(20, '正在原目录生成浏览器 MP4…');
      while (token === state.importJobToken) {
        const result = await api(`/api/import-jobs/${payload.job.id}`);
        if (result.job.status === 'succeeded') break;
        if (['failed', 'cancelled'].includes(result.job.status)) {
          throw new Error(result.job.error?.message || 'AVI 转码未完成');
        }
        await new Promise((resolve) => setTimeout(resolve, IMPORT_JOB_POLL_MS));
      }
    }
    if (token !== state.importJobToken) return;
    state.uploadInProgress = false;
    updateUploadProgress(100, '项目已创建');
    clearSelectedUpload();
    dom.projectTitle.value = '';
    if (hasUnsavedWork()) {
      toast('标注项目已创建；请先保存当前修改，再从左侧打开新项目');
      await loadProjects();
    } else {
      await loadProjects(projectId);
      toast('已原地关联 Session');
    }
    setTimeout(() => {
      if (!state.uploadInProgress) dom.uploadProgress.hidden = true;
    }, 500);
  } catch (error) {
    state.localSessionSelection = null;
    renderLocalSessionSelection();
    uploadFailed(error.message);
    updateUploadButton();
  }
}

function uploadAviProject(file) {
  if (!state.importCapabilities?.available) {
    toast(`AVI 转码不可用：${state.importCapabilities?.reason || 'FFmpeg 未安装'}`, 'error');
    return;
  }
  const sessionBundle = state.createMode === 'session' ? state.selectedSessionBundle : null;
  state.uploadInProgress = true;
  const token = ++state.importJobToken;
  dom.uploadButton.disabled = true;
  dom.uploadProgress.hidden = false;
  updateUploadProgress(0, '正在上传 X-Plane AVI…');
  const params = new URLSearchParams({
    filename: file.name,
    title: resolveCreateProjectTitle(dom.projectTitle.value, state.createMode, sessionBundle),
  });
  const request = new XMLHttpRequest();
  request.open('POST', `/api/import-jobs?${params.toString()}`);
  request.setRequestHeader('Content-Type', file.type || 'video/x-msvideo');
  request.upload.addEventListener('progress', (event) => {
    if (event.lengthComputable) {
      updateUploadProgress((event.loaded / event.total) * 80, '正在上传 X-Plane AVI…');
    }
  });
  request.addEventListener('load', async () => {
    let payload;
    try { payload = JSON.parse(request.responseText || 'null'); } catch (_error) { payload = null; }
    if (request.status < 200 || request.status >= 300) {
      uploadFailed(payload?.error?.message || `AVI 上传失败（${request.status}）`);
      return;
    }
    updateUploadProgress(85, '正在转换为浏览器可播放的 MP4…');
    try {
      const projectId = payload.project.project.id;
      const jobId = payload.job.id;
      while (token === state.importJobToken) {
        const result = await api(`/api/import-jobs/${jobId}`);
        if (result.job.status === 'succeeded') {
          if (sessionBundle) await attachSourceSessionToProject(projectId, sessionBundle, false);
          state.uploadInProgress = false;
          updateUploadProgress(100, '转换完成');
          clearSelectedUpload();
          await loadProjects(projectId);
          toast('AVI 已转换并创建项目');
          return;
        }
        if (['failed', 'cancelled'].includes(result.job.status)) {
          throw new Error(result.job.error?.message || 'AVI 转码未完成');
        }
        await new Promise((resolve) => setTimeout(resolve, IMPORT_JOB_POLL_MS));
      }
    } catch (error) {
      uploadFailed(error.message);
    }
  });
  request.addEventListener('error', () => uploadFailed('AVI 上传连接中断'));
  request.send(file);
}

async function attachSourceSessionToProject(projectId, bundle, refresh = true) {
  if (!bundle) throw new Error('未选择采集 Session');
  const textFor = async (name) => bundle.byName.get(name)?.text() ?? null;
  const optionalNames = [
    'audio_manifest.json',
    'audio_timing.jsonl',
    'video_manifest.json',
    'video_processing.json',
  ];
  const [manifest, summary, setup, marks, checksums, ...optional] = await Promise.all([
    textFor('manifest.json'), textFor('session_summary.json'),
    textFor('session_setup_snapshot.json'), textFor('instructor_marks.jsonl'),
    textFor('checksums.sha256'), ...optionalNames.map(textFor),
  ]);
  const body = {
    manifest_text: manifest,
    session_summary_text: summary,
    session_setup_text: setup,
    instructor_marks_text: marks,
    checksums_text: checksums,
  };
  const optionalFields = [
    'audio_manifest_text',
    'audio_timing_text',
    'video_manifest_text',
    'video_processing_text',
  ];
  optional.forEach((value, index) => {
    if (value !== null) body[optionalFields[index]] = value;
  });
  const response = await api(`/api/projects/${projectId}/source-session`, {
    method: 'PUT', body,
  });
  const audioFile = bundle.byName.get('audio.wav');
  if (audioFile && response.source_session?.audio) {
    const audioResponse = await fetch(`/api/projects/${projectId}/source-session/audio`, {
      method: 'PUT', headers: { 'Content-Type': 'audio/wav' }, body: audioFile,
    });
    if (!audioResponse.ok) {
      const detail = await audioResponse.json().catch(() => null);
      throw new Error(detail?.error?.message || 'Session 元数据已关联，但 WAV 上传失败');
    }
  }
  if (refresh && state.project?.project?.id === projectId) {
    state.project = null;
    await selectProject(projectId);
  }
  return response.source_session;
}

function sourceSessionFromRecord(record) {
  return record && typeof record.source_session === 'object' ? record.source_session : null;
}

function sourceSession() {
  return sourceSessionFromRecord(state.project);
}

function cloneAlignmentAnchors(anchors) {
  if (!Array.isArray(anchors)) return [];
  return anchors.slice(0, 2).map((anchor) => ({
    marker_id: anchor.marker_id ?? null,
    source_kind: anchor.source_kind || 'manual',
    session_elapsed_us: Math.round(Number(anchor.session_elapsed_us) || 0),
    media_seconds: Number(anchor.media_seconds) || 0,
  }));
}

function parseTimeInput(value) {
  const text = String(value ?? '').trim();
  if (!text) return null;
  if (/^\d+(?:\.\d+)?$/.test(text)) return Number(text);
  const parts = text.split(':');
  if (parts.length < 2 || parts.length > 3 || parts.some((part) => !/^\d+(?:\.\d+)?$/.test(part))) return null;
  const seconds = Number(parts.pop());
  const minutes = Number(parts.pop());
  const hours = parts.length ? Number(parts.pop()) : 0;
  if (minutes >= 60 || seconds >= 60) return null;
  return hours * 3600 + minutes * 60 + seconds;
}

function validateAlignmentAnchors(anchors) {
  if (!Array.isArray(anchors) || anchors.length < 1 || anchors.length > 2) {
    return { valid: false, reason: '需要一个或两个人工观察锚点' };
  }
  const sorted = cloneAlignmentAnchors(anchors)
    .sort((left, right) => left.session_elapsed_us - right.session_elapsed_us);
  if (sorted.some((anchor) => anchor.session_elapsed_us < 0 || anchor.media_seconds < 0)) {
    return { valid: false, reason: '锚点时间不能为负数' };
  }
  if (sorted.length === 2) {
    const sessionSpan = (sorted[1].session_elapsed_us - sorted[0].session_elapsed_us) / 1e6;
    const mediaSpan = sorted[1].media_seconds - sorted[0].media_seconds;
    if (sessionSpan < ALIGNMENT_MIN_SECOND_ANCHOR_SPAN_SECONDS || mediaSpan <= 0) {
      return { valid: false, reason: '第二个锚点需与第一个相隔至少 30 秒' };
    }
    const scale = mediaSpan / sessionSpan;
    if (scale < 0.5 || scale > 2) return { valid: false, reason: '时间比例异常' };
  }
  return { valid: true, anchors: sorted };
}

function computeAlignmentFromAnchors(anchors) {
  const check = validateAlignmentAnchors(anchors);
  if (!check.valid) return null;
  const sorted = check.anchors;
  const scale = sorted.length === 2
    ? (sorted[1].media_seconds - sorted[0].media_seconds) /
      ((sorted[1].session_elapsed_us - sorted[0].session_elapsed_us) / 1e6)
    : 1;
  return {
    status: 'draft', anchors: sorted, scale,
    offset_seconds: sorted[0].media_seconds - scale * (sorted[0].session_elapsed_us / 1e6),
  };
}

function alignmentActionsAllowed(anchors) {
  return validateAlignmentAnchors(anchors).valid;
}

function computeAutomaticAlignment(source, mediaDuration) {
  if (!source) return null;
  const duration = Number(mediaDuration);
  const videoStartUs = Number(source.video?.start_request_elapsed_us);
  const videoStopUs = Number(source.video?.stop_request_elapsed_us);
  const hasVideoRange = Number.isFinite(videoStartUs) && videoStartUs >= 0
    && Number.isFinite(videoStopUs) && videoStopUs > videoStartUs;
  const startUs = hasVideoRange
    ? videoStartUs
    : Number(source.session_start_elapsed_us || 0);
  const endUs = hasVideoRange
    ? videoStopUs
    : Number(source.session_end_elapsed_us || source.duration_us || 0);
  const sessionSpanSeconds = (endUs - startUs) / 1e6;
  if (!Number.isFinite(startUs) || !Number.isFinite(endUs) || sessionSpanSeconds <= 0) return null;
  const scale = Number.isFinite(duration) && duration > 0 ? duration / sessionSpanSeconds : 1;
  if (!Number.isFinite(scale) || scale <= 0) return null;
  const offsetSeconds = -scale * (startUs / 1e6);
  return {
    status: 'automatic',
    anchors: [],
    scale,
    offset_seconds: offsetSeconds === 0 ? 0 : offsetSeconds,
    start_elapsed_us: startUs,
    end_elapsed_us: endUs,
  };
}

function activeAlignment(_allowDraft = true) {
  return computeAutomaticAlignment(sourceSession(), projectDuration());
}

function mapSessionElapsedUsToMedia(elapsedUs, alignment = activeAlignment()) {
  const seconds = Number(elapsedUs) / 1e6;
  if (!Number.isFinite(seconds)) return null;
  if (!alignment) return seconds;
  return Number(alignment.scale) * seconds + Number(alignment.offset_seconds);
}

function mapMediaToSessionElapsedUs(mediaSeconds, alignment = activeAlignment()) {
  const media = Number(mediaSeconds);
  const scale = Number(alignment?.scale ?? 1);
  const offset = Number(alignment?.offset_seconds ?? 0);
  if (!Number.isFinite(media) || !Number.isFinite(scale) || scale <= 0) return null;
  return Math.round(((media - offset) / scale) * 1e6);
}

function mapSessionElapsedUsToAudioSeconds(elapsedUs, timing = state.audioTiming) {
  const anchors = timing?.anchors;
  const rate = Number(timing?.sample_rate_hz);
  const target = Number(elapsedUs);
  if (!Array.isArray(anchors) || anchors.length < 2 || !Number.isFinite(rate) || rate <= 0) return null;
  if (target < anchors[0].elapsed_us || target > anchors[anchors.length - 1].elapsed_us) return null;
  for (let index = 1; index < anchors.length; index += 1) {
    const left = anchors[index - 1];
    const right = anchors[index];
    if (target > right.elapsed_us) continue;
    const span = right.elapsed_us - left.elapsed_us;
    const ratio = span > 0 ? (target - left.elapsed_us) / span : 0;
    const sample = left.sample_index + ratio * (right.sample_index - left.sample_index);
    return sample / rate;
  }
  return null;
}

function bindSourceSessionEvents() {
  dom.attachSession.addEventListener('click', () => dom.attachSessionFolder.click());
  dom.attachSessionFolder.addEventListener('change', async () => {
    if (!state.project || !dom.attachSessionFolder.files?.length) return;
    try {
      const bundle = buildSessionBundle(Array.from(dom.attachSessionFolder.files));
      await attachSourceSessionToProject(state.project.project.id, bundle, true);
      toast('Session 已关联');
    } catch (error) {
      toast(error.message, 'error');
    } finally {
      dom.attachSessionFolder.value = '';
    }
  });
  dom.addAlignmentAnchor.addEventListener('click', () => {
    const sessionSeconds = parseTimeInput(dom.alignmentSessionTime.value);
    if (sessionSeconds === null) {
      toast('请输入 Session T+，例如 01:23.4', 'error');
      return;
    }
    const anchor = {
      marker_id: dom.alignmentSessionTime.dataset.markerId || null,
      source_kind: dom.alignmentSessionTime.dataset.markerId ? 'sync_marker' : 'manual',
      session_elapsed_us: Math.round(sessionSeconds * 1e6),
      media_seconds: boundedCurrentTime(),
    };
    state.alignmentDraft = [...state.alignmentDraft, anchor].slice(-2);
    dom.alignmentSessionTime.dataset.markerId = '';
    dom.alignmentSessionTime.value = '';
    renderAlignment();
    renderSourceEvents();
  });
  dom.confirmAlignment.addEventListener('click', confirmAlignment);
  dom.resetAlignment.addEventListener('click', resetAlignment);
  dom.useSourceEventInterval.addEventListener('click', useSelectedSourceEventInterval);
  dom.clearSourceEventReference.addEventListener('click', () => {
    state.draftSourceEventId = null;
    renderSourceEventReference();
    refreshAnnotationDirty();
  });
  dom.audioToggle.addEventListener('click', toggleSessionAudio);
  dom.videoPlayer.addEventListener('timeupdate', () => {
    dom.alignmentMediaTime.textContent = formatTime(boundedCurrentTime());
    syncSessionAudio(false);
  });
  dom.videoPlayer.addEventListener('play', () => syncSessionAudio(true));
  dom.videoPlayer.addEventListener('pause', () => dom.sessionAudio.pause());
  dom.videoPlayer.addEventListener('seeked', () => syncSessionAudio(true));
  dom.videoPlayer.addEventListener('ended', () => dom.sessionAudio.pause());
  dom.playbackRate.addEventListener('change', () => syncSessionAudio(true));
  dom.sessionAudio.addEventListener('loadedmetadata', () => syncSessionAudio(true));
}

async function confirmAlignment() {
  if (!state.project || !alignmentActionsAllowed(state.alignmentDraft)) return;
  state.alignmentSaving = true;
  try {
    const result = await api(`/api/projects/${state.project.project.id}/source-session/alignment`, {
      method: 'PATCH', body: { anchors: state.alignmentDraft, confirm: true },
    });
    state.project.source_session.alignment = result.alignment;
    renderSourceSession();
    await prepareSessionAudio(state.project.project.id, state.projectRequestToken);
    toast('时间对齐已确认');
  } catch (error) {
    toast(error.message, 'error');
  } finally {
    state.alignmentSaving = false;
  }
}

async function resetAlignment() {
  if (!state.project) return;
  try {
    await api(`/api/projects/${state.project.project.id}/source-session/alignment`, { method: 'DELETE' });
    state.project.source_session.alignment = null;
    state.alignmentDraft = [];
    stopSessionAudio({ restoreVideoAudio: true });
    renderSourceSession();
  } catch (error) {
    toast(error.message, 'error');
  }
}

function renderSourceSession() {
  const source = sourceSession();
  dom.attachSession.textContent = source ? '更换 Session' : '关联 Session';
  dom.alignmentPanel.hidden = true;
  if (!source) {
    dom.sourceEventsStatus.textContent = '未关联采集 Session';
    dom.sourceEventTrack.replaceChildren();
    const empty = document.createElement('span');
    empty.className = 'source-event-empty';
    empty.textContent = '关联采集 Session 后显示事件';
    dom.sourceEventTrack.append(empty);
    dom.sourceEventSelection.hidden = true;
    return;
  }
  if (source.telemetry_usable === false) {
    dom.sourceEventsStatus.textContent = 'Telemetry is not usable; event metadata remains available';
  } else if (!source.collection_valid) {
    dom.sourceEventsStatus.textContent = 'Session 数据存在质量警告';
  }
  renderSourceEvents();
  renderSourceEventReference();
}

function renderAlignment() {
  const source = sourceSession();
  if (!source) return;
  const confirmed = source.alignment?.status === 'confirmed';
  const check = validateAlignmentAnchors(state.alignmentDraft);
  dom.alignmentStatus.textContent = confirmed ? '已确认' : state.alignmentDraft.length ? '待确认' : '未对齐';
  dom.alignmentStatus.classList.toggle('confirmed', confirmed);
  dom.alignmentAnchors.replaceChildren();
  state.alignmentDraft.forEach((anchor, index) => {
    const row = document.createElement('div');
    row.className = 'alignment-anchor';
    const text = document.createElement('span');
    text.textContent = `Anchor ${index + 1}: T+${formatTime(anchor.session_elapsed_us / 1e6)} -> ${formatTime(anchor.media_seconds)}`;
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'text-button';
    remove.textContent = 'Remove';
    remove.addEventListener('click', () => {
      state.alignmentDraft.splice(index, 1);
      renderAlignment();
      renderSourceEvents();
    });
    row.append(text, remove);
    dom.alignmentAnchors.append(row);
  });
  dom.alignmentWarning.textContent = check.valid
    ? (computeAlignmentFromAnchors(state.alignmentDraft)?.scale > 1.05 ||
       computeAlignmentFromAnchors(state.alignmentDraft)?.scale < 0.95
      ? 'Non-real-time recording: synchronized WAV will remain disabled.' : '')
    : check.reason;
  dom.confirmAlignment.disabled = !check.valid || state.alignmentSaving;
  renderSyncMarkerSuggestions();
}

function renderSyncMarkerSuggestions() {
  const markers = sourceSession()?.sync_markers || [];
  dom.syncMarkerSuggestions.replaceChildren();
  dom.syncMarkerSuggestions.hidden = markers.length === 0;
  for (const marker of markers) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'sync-marker-button';
    button.textContent = `${marker.label} · T+${formatTime(marker.elapsed_us / 1e6)}`;
    button.addEventListener('click', () => {
      dom.alignmentSessionTime.value = (marker.elapsed_us / 1e6).toFixed(3);
      dom.alignmentSessionTime.dataset.markerId = marker.marker_id;
      dom.alignmentSessionTime.focus();
    });
    dom.syncMarkerSuggestions.append(button);
  }
}

function renderSourceEvents() {
  const source = sourceSession();
  const events = source?.events || [];
  const aligned = Boolean(activeAlignment());
  const duration = projectDuration();
  dom.sourceEventTrack.replaceChildren();
  dom.sourceEventsStatus.textContent = events.length
    ? `${events.length} events · synchronized`
    : 'Session 中没有完整事件';
  if (!events.length || !duration) {
    const empty = document.createElement('span');
    empty.className = 'source-event-empty';
    empty.textContent = events.length ? '等待视频时长' : '没有可显示的事件';
    dom.sourceEventTrack.append(empty);
    return;
  }
  for (const event of events) {
    const start = mapSessionElapsedUsToMedia(event.start_elapsed_us);
    const end = mapSessionElapsedUsToMedia(event.end_elapsed_us);
    if (!Number.isFinite(start) || !Number.isFinite(end)) continue;
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'source-event-segment';
    button.classList.toggle('provisional', !aligned);
    button.classList.toggle('selected', state.selectedSourceEventId === event.source_event_id);
    button.classList.toggle('incomplete', Boolean(event.incomplete));
    button.style.left = `${Math.max(0, Math.min(100, start / duration * 100))}%`;
    button.style.width = `${Math.max(0.8, Math.min(100, (end - start) / duration * 100))}%`;
    button.title = `${event.event_label} · ${formatTime(start)} - ${formatTime(end)}`;
    button.setAttribute('aria-label', button.title);
    button.addEventListener('click', () => selectSourceEvent(event));
    dom.sourceEventTrack.append(button);
  }
  const selected = events.find((event) => event.source_event_id === state.selectedSourceEventId);
  dom.sourceEventSelection.hidden = !selected;
  if (selected) {
    const start = mapSessionElapsedUsToMedia(selected.start_elapsed_us);
    const end = mapSessionElapsedUsToMedia(selected.end_elapsed_us);
    dom.sourceEventSelectionTitle.textContent = selected.event_label;
    dom.sourceEventSelectionMeta.textContent = `${formatTime(start)} - ${formatTime(end)}${selected.score ? ` · score ${selected.score}` : ''}`;
    dom.useSourceEventInterval.disabled = !aligned || end <= start;
  }
}

function selectSourceEvent(event) {
  state.selectedSourceEventId = event.source_event_id;
  const start = mapSessionElapsedUsToMedia(event.start_elapsed_us);
  if (Number.isFinite(start)) seekTo(start);
  renderSourceEvents();
}

function useSelectedSourceEventInterval() {
  const source = sourceSession();
  const alignment = activeAlignment();
  if (!source || !alignment) return;
  const event = source.events.find((item) => item.source_event_id === state.selectedSourceEventId);
  if (!event) return;
  const start = mapSessionElapsedUsToMedia(event.start_elapsed_us, alignment);
  const end = mapSessionElapsedUsToMedia(event.end_elapsed_us, alignment);
  if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;
  state.draftStart = Math.max(0, start);
  state.draftEnd = Math.min(projectDuration(), end);
  state.draftSourceEventId = event.source_event_id;
  renderDraftRange();
  renderSourceEventReference();
  refreshAnnotationDirty();
}

function renderSourceEventReference() {
  const event = sourceSession()?.events?.find(
    (item) => item.source_event_id === state.draftSourceEventId,
  );
  dom.sourceEventReference.hidden = !event;
  dom.sourceEventReferenceLabel.textContent = event?.event_label || '';
}

async function prepareSessionAudio(projectId, requestToken) {
  stopSessionAudio({ restoreVideoAudio: true });
  const source = sourceSession();
  const audio = source?.audio;
  const alignment = activeAlignment();
  const audioUsable = audio?.usable ?? audio?.capture_valid;
  if (!audio?.uploaded || !audioUsable || !alignment) {
    renderAudioStatus(audio ? 'Session WAV unavailable' : 'WAV unavailable');
    return;
  }
  try {
    const timing = await api(audio.timing_url);
    if (requestToken !== state.projectRequestToken || state.project?.project?.id !== projectId) return;
    state.audioTiming = timing;
    state.audioReady = true;
    state.audioEnabled = true;
    state.audioPlayBlocked = false;
    state.videoMutedBeforeSessionAudio = dom.videoPlayer.muted;
    dom.videoPlayer.muted = true;
    dom.sessionAudio.src = audio.stream_url;
    dom.sessionAudio.load();
    renderAudioStatus('Session WAV on');
  } catch (error) {
    renderAudioStatus('WAV timing invalid');
    toast(error.message, 'error');
  }
}

function renderAudioStatus(label) {
  dom.audioStatus.textContent = label;
  dom.audioToggle.disabled = !state.audioReady;
  dom.audioToggle.setAttribute('aria-pressed', String(state.audioEnabled));
  dom.audioToggle.title = label;
}

function toggleSessionAudio() {
  if (!state.audioReady) return;
  if (state.audioPlayBlocked) {
    state.audioPlayBlocked = false;
    state.audioEnabled = true;
    dom.videoPlayer.muted = true;
    renderAudioStatus('Session WAV on');
    syncSessionAudio(true);
    return;
  }
  state.audioEnabled = !state.audioEnabled;
  if (state.audioEnabled) {
    state.videoMutedBeforeSessionAudio = dom.videoPlayer.muted;
    dom.videoPlayer.muted = true;
    syncSessionAudio(true);
  } else {
    stopSessionAudio({ restoreVideoAudio: true, keepReady: true });
  }
  renderAudioStatus(state.audioEnabled ? 'Session WAV on' : 'Session WAV');
}

function stopSessionAudio({ restoreVideoAudio = false, keepReady = false } = {}) {
  if (dom.sessionAudio) {
    dom.sessionAudio.pause();
    if (!keepReady) {
      dom.sessionAudio.removeAttribute('src');
      dom.sessionAudio.load();
    }
  }
  if (restoreVideoAudio && dom.videoPlayer) dom.videoPlayer.muted = state.videoMutedBeforeSessionAudio;
  state.audioEnabled = false;
  state.audioPlayBlocked = false;
  state.audioTiming = keepReady ? state.audioTiming : null;
  state.audioReady = keepReady && Boolean(state.audioTiming);
  if (dom.audioToggle) renderAudioStatus(state.audioReady ? 'Session WAV' : 'WAV unavailable');
}

function syncSessionAudio(force) {
  if (!state.audioEnabled || !state.audioReady) return;
  if (dom.sessionAudio.readyState < 1) return;
  const elapsed = mapMediaToSessionElapsedUs(boundedCurrentTime(), activeAlignment(false));
  const audioSeconds = mapSessionElapsedUsToAudioSeconds(elapsed);
  if (audioSeconds === null) {
    dom.sessionAudio.pause();
    return;
  }
  const boundedAudioSeconds = Number.isFinite(dom.sessionAudio.duration)
    ? Math.min(audioSeconds, Math.max(0, dom.sessionAudio.duration - 0.001))
    : audioSeconds;
  const drift = Math.abs((Number(dom.sessionAudio.currentTime) || 0) - boundedAudioSeconds);
  if (force || drift > AUDIO_DRIFT_SEEK_SECONDS) dom.sessionAudio.currentTime = boundedAudioSeconds;
  const alignment = activeAlignment();
  const rate = dom.videoPlayer.playbackRate / Number(alignment?.scale || 1);
  dom.sessionAudio.playbackRate = Math.max(0.25, Math.min(4, rate));
  if (!dom.videoPlayer.paused && dom.sessionAudio.paused) {
    dom.sessionAudio.play().then(() => {
      state.audioPlayBlocked = false;
    }).catch(() => {
      state.audioPlayBlocked = true;
      renderAudioStatus('Click audio to enable WAV');
    });
  }
}

function bindPlayerEvents() {
  dom.playButton.addEventListener("click", togglePlayback);
  dom.backButton.addEventListener("click", () => seekTo(dom.videoPlayer.currentTime - 5));
  dom.forwardButton.addEventListener("click", () => seekTo(dom.videoPlayer.currentTime + 5));
  dom.playbackRate.addEventListener("change", () => {
    dom.videoPlayer.playbackRate = Number(dom.playbackRate.value);
  });
  dom.videoPlayer.addEventListener("timeupdate", renderPlaybackPosition);
  dom.videoPlayer.addEventListener("durationchange", handleDurationAvailable);
  dom.videoPlayer.addEventListener("loadedmetadata", handleDurationAvailable);
  dom.videoPlayer.addEventListener("play", renderPlaybackState);
  dom.videoPlayer.addEventListener("pause", renderPlaybackState);
  dom.videoPlayer.addEventListener("ended", renderPlaybackState);
  dom.videoPlayer.addEventListener("error", () => {
    if (state.project) dom.videoMessage.hidden = false;
  });

  dom.setStart.addEventListener("click", () => {
    if (state.annotationSaving) return;
    state.draftStart = boundedCurrentTime();
    if (state.draftEnd !== null && state.draftEnd <= state.draftStart) state.draftEnd = null;
    refreshAnnotationDirty();
    renderDraftRange();
  });
  dom.setEnd.addEventListener("click", () => {
    if (state.annotationSaving) return;
    state.draftEnd = boundedCurrentTime();
    if (state.draftStart !== null && state.draftStart >= state.draftEnd) state.draftStart = null;
    refreshAnnotationDirty();
    renderDraftRange();
  });
  dom.clearRange.addEventListener("click", () => {
    if (state.annotationSaving) return;
    state.draftStart = null;
    state.draftEnd = null;
    refreshAnnotationDirty();
    renderDraftRange();
  });
  renderPlaybackState();
}

function togglePlayback() {
  if (!state.project) return;
  if (dom.videoPlayer.paused) {
    dom.videoPlayer.play().catch((error) => {
      if (error?.name === "NotSupportedError") {
        toast("浏览器不支持该视频编码，建议转换为 H.264 + AAC 的 MP4", "error");
      } else if (error?.name === "NotAllowedError") {
        toast("浏览器阻止了播放，请再次点击播放按钮", "error");
      } else {
        toast(`视频播放失败：${error?.message || "未知错误"}`, "error");
      }
    });
  } else {
    dom.videoPlayer.pause();
  }
}

function setPlaybackButtonState(button, playing) {
  const playIcon = button.querySelector(".play-icon");
  const pauseIcon = button.querySelector(".pause-icon");
  playIcon.toggleAttribute("hidden", playing);
  pauseIcon.toggleAttribute("hidden", !playing);
  const label = playing ? "暂停" : "播放";
  button.setAttribute("aria-label", label);
  button.setAttribute("aria-pressed", playing ? "true" : "false");
  button.title = label;
}

function renderPlaybackState() {
  const playing = !dom.videoPlayer.paused && !dom.videoPlayer.ended;
  setPlaybackButtonState(dom.playButton, playing);
}

async function handleDurationAvailable() {
  const duration = dom.videoPlayer.duration;
  if (!state.project || !Number.isFinite(duration) || duration <= 0) return;
  renderTimelineScale();
  renderPlaybackPosition();
  renderSourceEvents();
  const stored = state.project.project.video.duration_seconds;
  if (stored !== null && Math.abs(stored - duration) < 0.05) return;
  try {
    const updated = await api(`/api/projects/${state.project.project.id}`, {
      method: "PATCH",
      body: { duration_seconds: duration },
    });
    if (state.project?.project?.id === updated.project.id) {
      state.project.project = updated.project;
      state.project.schema_version = updated.schema_version;
      renderProjectDetails();
      renderTimelineScale();
      renderTimelineAnnotations();
      renderDraftRange();
      refreshProjectSummaries();
    }
  } catch (error) {
    toast(`视频时长保存失败：${error.message}`, "error");
  }
}

function renderPlaybackPosition() {
  const duration = projectDuration();
  const current = Number.isFinite(dom.videoPlayer.currentTime) ? dom.videoPlayer.currentTime : 0;
  dom.currentTime.textContent = formatTime(current);
  dom.totalTime.textContent = formatTime(duration);
  const percent = duration > 0 ? Math.min(100, Math.max(0, (current / duration) * 100)) : 0;
  dom.playhead.style.left = `${percent}%`;
  dom.timeline.setAttribute("aria-valuenow", current.toFixed(1));
  dom.timeline.setAttribute("aria-valuemax", duration.toFixed(1));
}

function seekTo(time) {
  const duration = projectDuration();
  if (!duration) return;
  dom.videoPlayer.currentTime = Math.max(0, Math.min(duration, time));
  renderPlaybackPosition();
}

function bindTimelineEvents() {
  dom.timeline.addEventListener("pointerdown", (event) => {
    if (!projectDuration() || state.annotationSaving) return;
    dom.timeline.setPointerCapture(event.pointerId);
    state.timelinePointer = {
      id: event.pointerId,
      startX: event.clientX,
      startTime: timelineTime(event.clientX),
      originalStart: state.draftStart,
      originalEnd: state.draftEnd,
      moved: false,
    };
  });
  dom.timeline.addEventListener("pointermove", (event) => {
    const pointer = state.timelinePointer;
    if (!pointer || pointer.id !== event.pointerId) return;
    if (Math.abs(event.clientX - pointer.startX) >= 4) pointer.moved = true;
    if (!pointer.moved) return;
    const current = timelineTime(event.clientX);
    state.draftStart = Math.min(pointer.startTime, current);
    state.draftEnd = Math.max(pointer.startTime, current);
    refreshAnnotationDirty();
    renderDraftRange();
  });
  const finishPointer = (event) => {
    const pointer = state.timelinePointer;
    if (!pointer || pointer.id !== event.pointerId) return;
    if (event.type === "pointercancel") {
      state.draftStart = pointer.originalStart;
      state.draftEnd = pointer.originalEnd;
      state.timelinePointer = null;
      refreshAnnotationDirty();
      renderDraftRange();
      return;
    }
    if (!pointer.moved) {
      seekTo(timelineTime(event.clientX));
    } else if (state.draftEnd - state.draftStart < 0.05) {
      state.draftStart = null;
      state.draftEnd = null;
      refreshAnnotationDirty();
      renderDraftRange();
    }
    state.timelinePointer = null;
  };
  dom.timeline.addEventListener("pointerup", finishPointer);
  dom.timeline.addEventListener("pointercancel", finishPointer);
  dom.timeline.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    if (event.key === "Home") seekTo(0);
    if (event.key === "End") seekTo(projectDuration());
    if (event.key === "ArrowLeft") seekTo(dom.videoPlayer.currentTime - (event.shiftKey ? 5 : 1));
    if (event.key === "ArrowRight") seekTo(dom.videoPlayer.currentTime + (event.shiftKey ? 5 : 1));
  });
}

function timelineTime(clientX) {
  const rect = dom.timeline.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  return ratio * projectDuration();
}

function renderTimelineScale() {
  const duration = projectDuration();
  dom.timelineQuarter.textContent = formatTime(duration * 0.25, false);
  dom.timelineHalf.textContent = formatTime(duration * 0.5, false);
  dom.timelineThreeQuarter.textContent = formatTime(duration * 0.75, false);
  dom.timelineEnd.textContent = formatTime(duration, false);
}

function renderTimelineAnnotations() {
  dom.timelineAnnotations.replaceChildren();
  const duration = projectDuration();
  if (!duration || !state.project) return;
  for (const annotation of state.project.evaluation.annotations) {
    const segment = document.createElement("span");
    segment.className = `annotation-segment ${annotationTone(annotation)}`;
    segment.style.left = `${Math.max(0, (annotation.start_time / duration) * 100)}%`;
    segment.style.width = `${Math.max(0.12, ((annotation.end_time - annotation.start_time) / duration) * 100)}%`;
    segment.title = `${formatTime(annotation.start_time)} – ${formatTime(annotation.end_time)}`;
    dom.timelineAnnotations.append(segment);
  }
}

function annotationTone(annotation) {
  const values = Object.values(annotation.competency_flags || {});
  if (values.includes(0)) return "negative";
  if (values.includes(1)) return "positive";
  return "neutral";
}

function renderDraftRange() {
  const hasBoth = state.draftStart !== null && state.draftEnd !== null;
  const start = hasBoth ? Math.min(state.draftStart, state.draftEnd) : state.draftStart;
  const end = hasBoth ? Math.max(state.draftStart, state.draftEnd) : state.draftEnd;
  dom.draftStart.textContent = start === null ? "--:--.-" : formatTime(start);
  dom.draftEnd.textContent = end === null ? "--:--.-" : formatTime(end);
  dom.draftRange.hidden = !hasBoth;

  if (hasBoth && projectDuration() > 0) {
    dom.draftRange.style.left = `${(start / projectDuration()) * 100}%`;
    dom.draftRange.style.width = `${((end - start) / projectDuration()) * 100}%`;
    dom.draftDuration.textContent = `${(end - start).toFixed(1)} 秒`;
    dom.draftDuration.classList.add("active");
  } else {
    dom.draftDuration.textContent = "未选择";
    dom.draftDuration.classList.remove("active");
  }
  updateAnnotationValidation();
}

function buildCompetencyControls() {
  for (const dimension of DIMENSIONS) {
    const row = document.createElement("div");
    row.className = "flag-row";
    const label = document.createElement("span");
    label.className = "flag-row-label";
    label.textContent = dimension.label;
    const buttons = document.createElement("div");
    buttons.className = "flag-buttons";
    for (const option of FLAG_OPTIONS) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "flag-button";
      button.dataset.dimension = dimension.key;
      button.dataset.value = option.value === null ? "null" : String(option.value);
      button.textContent = option.label;
      button.setAttribute("aria-label", `${dimension.label}：${option.label}`);
      button.addEventListener("click", () => {
        state.flags[dimension.key] = option.value;
        refreshAnnotationDirty();
        renderFlagSelection();
      });
      buttons.append(button);
    }
    row.append(label, buttons);
    dom.competencyFlags.append(row);
  }
  renderFlagSelection();
}

function renderFlagSelection() {
  for (const button of dom.competencyFlags.querySelectorAll(".flag-button")) {
    const selected = state.flags[button.dataset.dimension];
    const serialised = selected === null ? "null" : String(selected);
    button.classList.toggle("selected", serialised === button.dataset.value);
    button.setAttribute("aria-pressed", serialised === button.dataset.value ? "true" : "false");
  }
}

function bindFormEvents() {
  dom.annotationForm.addEventListener("submit", saveAnnotation);
  dom.cancelEdit.addEventListener("click", () => resetAnnotationForm({ keepRange: false }));
  dom.annotationSort.addEventListener("change", renderAnnotations);
  dom.scoringForm.addEventListener("submit", saveScoring);
  for (const field of [
    dom.videoEvent,
    dom.objectiveEvidence,
    dom.competencyReasoning,
    dom.idealDiscussion,
  ]) {
    field.addEventListener("input", () => {
      refreshAnnotationDirty();
    });
  }
  dom.scoringForm.addEventListener("input", () => {
    state.scoringDirty = true;
    updateDirtySaveState();
  });
  dom.scoringForm.addEventListener("change", () => {
    state.scoringDirty = true;
    updateDirtySaveState();
  });
}

function validDraftRange() {
  if (state.draftStart === null || state.draftEnd === null) return false;
  const start = Math.min(state.draftStart, state.draftEnd);
  const end = Math.max(state.draftStart, state.draftEnd);
  return end - start >= 0.05 && start >= 0 && end <= projectDuration() + 0.5;
}

function updateAnnotationValidation() {
  const valid = validDraftRange();
  dom.saveAnnotation.disabled = !valid || state.annotationSaving;
  if (valid) {
    const start = Math.min(state.draftStart, state.draftEnd);
    const end = Math.max(state.draftStart, state.draftEnd);
    dom.annotationValidation.textContent = `将保存 ${formatTime(start)} – ${formatTime(end)}`;
    dom.annotationValidation.classList.add("ready");
  } else {
    dom.annotationValidation.textContent = "请先选择有效的时间段";
    dom.annotationValidation.classList.remove("ready");
  }
}

async function saveAnnotation(event) {
  event.preventDefault();
  if (
    !state.project ||
    !validDraftRange() ||
    state.projectLoading ||
    state.annotationSaving ||
    state.scoringSaving ||
    state.participantMetadataSaving
  ) return;
  const start = Math.min(state.draftStart, state.draftEnd);
  const end = Math.max(state.draftStart, state.draftEnd);
  const texts = {
    video_event: dom.videoEvent.value.trim(),
    objective_evidence: dom.objectiveEvidence.value.trim(),
    competency_reasoning: dom.competencyReasoning.value.trim(),
    ideal_discussion: dom.idealDiscussion.value.trim(),
  };
  const payload = {
    start_time: start,
    end_time: end,
    competency_flags: { ...state.flags },
    ...texts,
    comment: Object.values(texts).filter(Boolean).join("\n\n"),
  };
  if (state.draftSourceEventId) payload.source_event_id = state.draftSourceEventId;
  const projectId = state.project.project.id;
  const editingId = state.editingAnnotationId;
  const endpoint = editingId
    ? `/api/projects/${projectId}/annotations/${editingId}`
    : `/api/projects/${projectId}/annotations`;
  state.projectRequestToken += 1;
  state.annotationSaving = true;
  setAnnotationFormDisabled(true);
  setAnnotationCardActionsDisabled(true);
  setSaveState("保存中", true);
  try {
    const annotation = await api(endpoint, {
      method: editingId ? "PATCH" : "POST",
      body: payload,
    });
    if (state.project?.project?.id !== projectId) {
      state.annotationSaving = false;
      setAnnotationFormDisabled(false);
      setAnnotationCardActionsDisabled(false);
      toast("标注已保存到原项目");
      refreshProjectSummaries();
      return;
    }
    const annotations = state.project.evaluation.annotations;
    if (editingId) {
      const index = annotations.findIndex((item) => item.id === editingId);
      if (index >= 0) annotations[index] = annotation;
    } else {
      annotations.push(annotation);
    }
    state.annotationSaving = false;
    setAnnotationFormDisabled(false);
    setAnnotationCardActionsDisabled(false);
    resetAnnotationForm({ keepRange: false });
    renderAnnotations();
    renderTimelineAnnotations();
    updateDirtySaveState();
    toast(editingId ? "标注已更新" : "标注已保存");
    refreshProjectSummaries();
  } catch (error) {
    state.annotationSaving = false;
    setAnnotationFormDisabled(false);
    setAnnotationCardActionsDisabled(false);
    if (state.project?.project?.id === projectId) {
      setSaveState("保存失败");
      updateAnnotationValidation();
    }
    toast(error.message, "error");
  }
}

function setAnnotationCardActionsDisabled(disabled) {
  for (const control of dom.annotationList.querySelectorAll("button")) {
    control.disabled = disabled;
  }
}

function setAnnotationFormDisabled(disabled) {
  for (const control of dom.annotationForm.querySelectorAll("button, textarea")) {
    if (control !== dom.saveAnnotation) control.disabled = disabled;
  }
  dom.cancelEdit.disabled = disabled;
  dom.setStart.disabled = disabled;
  dom.setEnd.disabled = disabled;
  dom.clearRange.disabled = disabled;
  dom.timeline.setAttribute("aria-disabled", disabled ? "true" : "false");
  dom.timeline.classList.toggle("disabled", disabled);
  updateAnnotationValidation();
}

function resetAnnotationForm({ keepRange }) {
  state.editingAnnotationId = null;
  state.draftSourceEventId = null;
  state.flags = defaultFlags();
  dom.videoEvent.value = "";
  dom.objectiveEvidence.value = "";
  dom.competencyReasoning.value = "";
  dom.idealDiscussion.value = "";
  dom.annotationFormTitle.textContent = "添加胜任力标注";
  dom.saveAnnotation.textContent = "保存标注";
  dom.cancelEdit.hidden = true;
  if (!keepRange) {
    state.draftStart = null;
    state.draftEnd = null;
  }
  renderFlagSelection();
  renderDraftRange();
  renderSourceEventReference();
  markAnnotationBaseline();
}

function renderAnnotations() {
  dom.annotationList.replaceChildren();
  const annotations = [...(state.project?.evaluation?.annotations || [])];
  dom.annotationCount.textContent = String(annotations.length);
  if (dom.annotationSort.value === "newest") {
    annotations.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
  } else {
    annotations.sort((a, b) => a.start_time - b.start_time || a.end_time - b.end_time);
  }
  if (!annotations.length) {
    const empty = document.createElement("div");
    empty.className = "annotation-empty";
    empty.textContent = "暂无标注。\n在上方时间轴拖动选择一个片段，然后填写左侧证据。";
    dom.annotationList.append(empty);
    return;
  }
  for (const annotation of annotations) dom.annotationList.append(annotationCard(annotation));
}

function annotationCard(annotation) {
  const card = document.createElement("article");
  card.className = "annotation-card";
  const header = document.createElement("div");
  header.className = "annotation-card-header";
  const time = document.createElement("button");
  time.type = "button";
  time.className = "annotation-time";
  time.textContent = `${formatTime(annotation.start_time)} – ${formatTime(annotation.end_time)}`;
  time.title = "跳转到片段起点";
  time.disabled = state.annotationSaving || state.projectLoading;
  time.addEventListener("click", () => seekTo(annotation.start_time));
  const actions = document.createElement("div");
  actions.className = "card-actions";
  const edit = document.createElement("button");
  edit.type = "button";
  edit.className = "card-action";
  edit.textContent = "编辑";
  edit.disabled = state.annotationSaving || state.projectLoading;
  edit.addEventListener("click", () => editAnnotation(annotation));
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "card-action delete";
  remove.textContent = "删除";
  remove.disabled = state.annotationSaving || state.projectLoading;
  remove.addEventListener("click", () => deleteAnnotation(annotation));
  actions.append(edit, remove);
  header.append(time, actions);

  const flags = document.createElement("div");
  flags.className = "card-flags";
  for (const dimension of DIMENSIONS) {
    const value = annotation.competency_flags?.[dimension.key];
    if (value === null || value === undefined) continue;
    const chip = document.createElement("span");
    chip.className = `flag-chip ${value === 1 ? "positive" : "negative"}`;
    chip.textContent = `${dimension.label} · ${value === 1 ? "体现" : "未体现"}`;
    flags.append(chip);
  }
  if (!flags.children.length) {
    const chip = document.createElement("span");
    chip.className = "flag-chip";
    chip.textContent = "胜任力不相关";
    flags.append(chip);
  }

  const excerptText = annotation.objective_evidence || annotation.video_event ||
    annotation.competency_reasoning || annotation.ideal_discussion || annotation.comment;
  card.append(header, flags);
  if (excerptText) {
    const excerpt = document.createElement("p");
    excerpt.className = "annotation-excerpt";
    excerpt.textContent = excerptText;
    card.append(excerpt);
  }
  return card;
}

function editAnnotation(annotation) {
  if (state.annotationSaving || state.projectLoading) return;
  if (state.editingAnnotationId === annotation.id) return;
  if (state.annotationDirty) {
    const confirmed = window.confirm("当前标注草稿尚未保存，确认放弃并编辑另一条标注吗？");
    if (!confirmed) return;
  }
  state.editingAnnotationId = annotation.id;
  state.draftStart = annotation.start_time;
  state.draftEnd = annotation.end_time;
  state.draftSourceEventId = annotation.source_event_id || null;
  state.flags = { ...defaultFlags(), ...(annotation.competency_flags || {}) };
  dom.videoEvent.value = annotation.video_event || "";
  dom.objectiveEvidence.value = annotation.objective_evidence || "";
  dom.competencyReasoning.value = annotation.competency_reasoning || "";
  dom.idealDiscussion.value = annotation.ideal_discussion || "";
  dom.annotationFormTitle.textContent = "编辑胜任力标注";
  dom.saveAnnotation.textContent = "更新标注";
  dom.cancelEdit.hidden = false;
  renderFlagSelection();
  renderDraftRange();
  renderSourceEventReference();
  markAnnotationBaseline();
  seekTo(annotation.start_time);
  dom.annotationForm.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function deleteAnnotation(annotation) {
  if (
    !state.project ||
    state.annotationSaving ||
    state.scoringSaving ||
    state.participantMetadataSaving ||
    state.projectLoading
  ) return;
  const unsavedWarning = state.editingAnnotationId === annotation.id && state.annotationDirty
    ? "\n当前正在编辑的未保存草稿也会丢失。"
    : "";
  const confirmed = window.confirm(
    `确认删除 ${formatTime(annotation.start_time)} – ${formatTime(annotation.end_time)} 的标注吗？${unsavedWarning}`,
  );
  if (!confirmed) return;
  const projectId = state.project.project.id;
  state.annotationSaving = true;
  setAnnotationFormDisabled(true);
  setAnnotationCardActionsDisabled(true);
  setSaveState("删除中", true);
  try {
    await api(`/api/projects/${projectId}/annotations/${annotation.id}`, {
      method: "DELETE",
    });
    if (state.project?.project?.id !== projectId) {
      state.annotationSaving = false;
      setAnnotationFormDisabled(false);
      setAnnotationCardActionsDisabled(false);
      toast("标注已从原项目删除");
      refreshProjectSummaries();
      return;
    }
    state.project.evaluation.annotations = state.project.evaluation.annotations.filter(
      (item) => item.id !== annotation.id,
    );
    if (state.editingAnnotationId === annotation.id) resetAnnotationForm({ keepRange: false });
    state.annotationSaving = false;
    setAnnotationFormDisabled(false);
    renderAnnotations();
    renderTimelineAnnotations();
    updateDirtySaveState();
    toast("标注已删除");
    refreshProjectSummaries();
  } catch (error) {
    state.annotationSaving = false;
    setAnnotationFormDisabled(false);
    setAnnotationCardActionsDisabled(false);
    if (state.project?.project?.id === projectId) setSaveState("删除失败");
    toast(error.message, "error");
  }
}

function buildScoringControls() {
  for (const dimension of DIMENSIONS) {
    const row = document.createElement("div");
    row.className = "score-row";
    row.dataset.dimension = dimension.key;
    const label = document.createElement("span");
    label.className = "score-row-label";
    label.textContent = dimension.label;
    const select = document.createElement("select");
    select.className = "select-input score-select";
    select.setAttribute("aria-label", `${dimension.label}评分`);
    const empty = document.createElement("option");
    empty.value = "";
    empty.textContent = "未评分";
    select.append(empty);
    for (let value = 1; value <= 5; value += 1) {
      const option = document.createElement("option");
      option.value = String(value);
      option.textContent = `${value} · ${RATING_LABELS[value]}`;
      select.append(option);
    }
    const comment = document.createElement("input");
    comment.className = "text-input score-comment";
    comment.maxLength = 20000;
    comment.placeholder = "评分说明（可选）";
    comment.setAttribute("aria-label", `${dimension.label}评分说明`);
    row.append(label, select, comment);
    dom.dimensionScores.append(row);
  }
}

function renderScoring() {
  const evaluation = state.project?.evaluation;
  if (!evaluation) return;
  dom.instructorName.value = evaluation.instructor_name || "";
  dom.overallComment.value = evaluation.overall_comment || "";
  for (const row of dom.dimensionScores.querySelectorAll(".score-row")) {
    const score = evaluation.dimension_scores?.[row.dataset.dimension];
    row.querySelector(".score-select").value = score ? String(score.score) : "";
    row.querySelector(".score-comment").value = score?.comment || "";
  }
}

async function saveScoring(event) {
  event.preventDefault();
  if (
    !state.project ||
    state.projectLoading ||
    state.scoringSaving ||
    state.annotationSaving ||
    state.participantMetadataSaving
  ) return;
  const scores = {};
  const projectId = state.project.project.id;
  for (const row of dom.dimensionScores.querySelectorAll(".score-row")) {
    const rawScore = row.querySelector(".score-select").value;
    if (!rawScore) continue;
    scores[row.dataset.dimension] = {
      score: Number(rawScore),
      comment: row.querySelector(".score-comment").value.trim(),
    };
  }
  state.scoringSaving = true;
  state.projectRequestToken += 1;
  setScoringFormDisabled(true);
  setSaveState("保存中", true);
  try {
    const evaluation = await api(
      `/api/projects/${projectId}/evaluation`,
      {
        method: "PUT",
        body: {
          instructor_name: dom.instructorName.value.trim(),
          dimension_scores: scores,
          overall_comment: dom.overallComment.value.trim(),
        },
      },
    );
    if (state.project?.project?.id !== projectId) {
      state.scoringSaving = false;
      setScoringFormDisabled(false);
      toast("总体评分已保存到原项目");
      refreshProjectSummaries();
      return;
    }
    Object.assign(state.project.evaluation, {
      instructor_name: evaluation.instructor_name,
      dimension_scores: evaluation.dimension_scores,
      overall_comment: evaluation.overall_comment,
      updated_at: evaluation.updated_at,
    });
    state.scoringSaving = false;
    setScoringFormDisabled(false);
    state.scoringDirty = false;
    updateDirtySaveState();
    toast("总体评分已保存");
    refreshProjectSummaries();
  } catch (error) {
    state.scoringSaving = false;
    setScoringFormDisabled(false);
    if (state.project?.project?.id === projectId) setSaveState("保存失败");
    toast(error.message, "error");
  }
}

function setScoringFormDisabled(disabled) {
  for (const control of dom.scoringForm.querySelectorAll("input, select, textarea, button")) {
    control.disabled = disabled;
  }
}

async function refreshProjectSummaries() {
  try {
    state.projects = await api("/api/projects");
    renderProjectList();
  } catch (_error) {
    // The active project is already saved; a stale sidebar is non-fatal.
  }
}

function bindKeyboardShortcuts() {
  document.addEventListener("keydown", (event) => {
    const target = event.target;
    const editingText = target instanceof HTMLInputElement ||
      target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement ||
      target?.isContentEditable;
    const interactive = target instanceof Element && target.closest("button, a, [role='button']");
    if (editingText || interactive || !state.project || state.projectLoading) return;
    if (event.key === " ") {
      event.preventDefault();
      togglePlayback();
    } else if (event.key.toLowerCase() === "j") {
      seekTo(dom.videoPlayer.currentTime - 5);
    } else if (event.key.toLowerCase() === "l") {
      seekTo(dom.videoPlayer.currentTime + 5);
    } else if (event.key === "[") {
      if (state.annotationSaving) return;
      state.draftStart = boundedCurrentTime();
      refreshAnnotationDirty();
      renderDraftRange();
    } else if (event.key === "]") {
      if (state.annotationSaving) return;
      state.draftEnd = boundedCurrentTime();
      refreshAnnotationDirty();
      renderDraftRange();
    }
  });
}

function annotationSnapshot() {
  return JSON.stringify({
    editingId: state.editingAnnotationId,
    sourceEventId: state.draftSourceEventId,
    start: state.draftStart,
    end: state.draftEnd,
    flags: state.flags,
    videoEvent: dom.videoEvent.value,
    objectiveEvidence: dom.objectiveEvidence.value,
    competencyReasoning: dom.competencyReasoning.value,
    idealDiscussion: dom.idealDiscussion.value,
  });
}

function markAnnotationBaseline() {
  state.annotationBaseline = annotationSnapshot();
  state.annotationDirty = false;
  updateDirtySaveState();
}

function refreshAnnotationDirty() {
  state.annotationDirty = annotationSnapshot() !== state.annotationBaseline;
  updateDirtySaveState();
}

function updateDirtySaveState() {
  if (
    !state.project ||
    state.projectLoading ||
    state.annotationSaving ||
    state.scoringSaving ||
    state.participantMetadataSaving
  ) return;
  setSaveState(hasUnsavedWork() ? "未保存" : "已保存");
}

function hasUnsavedWork() {
  return (
    state.annotationDirty ||
    state.scoringDirty ||
    state.participantMetadataDirty
  );
}

function projectDuration() {
  if (Number.isFinite(dom.videoPlayer?.duration) && dom.videoPlayer.duration > 0) {
    return dom.videoPlayer.duration;
  }
  return Number(state.project?.project?.video?.duration_seconds) || 0;
}

function boundedCurrentTime() {
  return Math.max(0, Math.min(projectDuration(), Number(dom.videoPlayer.currentTime) || 0));
}

function setSaveState(label, saving = false) {
  if (!dom.saveState) return;
  dom.saveState.textContent = label;
  dom.saveState.classList.toggle("saving", saving);
}

function formatTime(seconds, tenths = true) {
  if (!Number.isFinite(seconds) || seconds < 0) return tenths ? "--:--.-" : "--:--";
  const totalTenths = Math.round(seconds * 10);
  const hours = Math.floor(totalTenths / 36000);
  const minutes = Math.floor((totalTenths % 36000) / 600);
  const wholeSeconds = Math.floor((totalTenths % 600) / 10);
  const fraction = totalTenths % 10;
  const prefix = hours > 0 ? `${hours}:${String(minutes).padStart(2, "0")}` : String(minutes).padStart(2, "0");
  return `${prefix}:${String(wholeSeconds).padStart(2, "0")}${tenths ? `.${fraction}` : ""}`;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "--";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value >= 10 || unit === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[unit]}`;
}

function shortDate(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "未知时间";
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date);
}

function toast(message, type = "success") {
  const element = document.createElement("div");
  element.className = `toast ${type}`;
  element.textContent = message;
  dom.toastRegion.append(element);
  setTimeout(() => element.remove(), 4200);
}
