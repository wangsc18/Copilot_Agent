#include "VideoTranscoder.h"

#include <nlohmann/json.hpp>
#include <windows.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using json = nlohmann::json;

constexpr const char* kChildEnvironment = "COPILOT_TEST_VIDEO_TRANSCODER_CHILD";
constexpr const char* kModeEnvironment = "COPILOT_TEST_VIDEO_TRANSCODER_MODE";

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

bool has_argument(int argc, char** argv, const std::string& expected) {
    for (int index = 1; index < argc; ++index) {
        if (argv[index] == expected) return true;
    }
    return false;
}

std::filesystem::path transcode_output_argument(int argc, char** argv) {
    for (int index = argc - 1; index >= 1; --index) {
        const auto path = std::filesystem::u8path(argv[index]);
        if (path.filename() == adaptive::kVideoTranscodePartialFilename) return path;
    }
    return {};
}

void write_fake_mp4(const std::filesystem::path& path) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    const unsigned char header[16] = {
        0, 0, 0, 16, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm', 0, 0, 0, 0,
    };
    output.write(reinterpret_cast<const char*>(header), sizeof(header));
    require(static_cast<bool>(output), "fake MP4 write failed");
}

int run_fake_ffmpeg(int argc, char** argv) {
    const char* raw_mode = std::getenv(kModeEnvironment);
    const std::string mode = raw_mode != nullptr ? raw_mode : "normal";
    const bool validation = has_argument(argc, argv, "blackdetect=d=0:pix_th=0.10:pic_th=0.98");
    const auto output = transcode_output_argument(argc, argv);
    const bool transcoding = !validation && !output.empty();
    const bool source_probe = !validation && !transcoding;
    for (int index = 1; index < argc; ++index) std::cerr << argv[index] << '\n';

    if ((mode == "hang" && source_probe) ||
        (mode == "hang_probe" && source_probe) ||
        (mode == "hang_transcode" && transcoding) ||
        (mode == "hang_validation" && validation)) {
        std::this_thread::sleep_for(std::chrono::seconds(30));
        return 25;
    }

    if (source_probe) {
        if (mode == "source_probe_fail") return 22;
    } else if (transcoding) {
        if (mode == "transcode_fail") return 23;
        write_fake_mp4(output);
    } else {
        if (mode == "validation_fail") return 26;
        if (mode == "all_black") {
            std::cerr << "[blackdetect] black_start:0 black_end:2 black_duration:2\n";
        } else {
            std::cerr << "[blackdetect] black_start:0 black_end:0.2 black_duration:0.2\n";
        }
    }
    std::int64_t duration_us = 2'000'000;
    if (mode == "duration_boundary" || mode == "duration_mismatch") {
        duration_us = source_probe ? 300'000'000 : 303'000'000;
        if (mode == "duration_mismatch" && validation) ++duration_us;
    }
    std::cout << "frame=20\n"
              << "out_time_us=" << duration_us << "\n"
              << "progress=end\n";
    return 0;
}

std::filesystem::path test_root() {
    const auto root = std::filesystem::temp_directory_path() /
                      ("adaptive-video-transcoder-tests-" + std::to_string(GetCurrentProcessId()));
    require(std::filesystem::weakly_canonical(root.parent_path()) ==
                std::filesystem::weakly_canonical(std::filesystem::temp_directory_path()),
            "test root escaped the temporary directory");
    require(root.filename().string().find("adaptive-video-transcoder-tests-") == 0,
            "test root name is unsafe");
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "tools");
    std::filesystem::create_directories(root / "sessions");
    return root;
}

void install_fake_ffmpeg(const std::filesystem::path& root) {
    wchar_t executable[MAX_PATH]{};
    const DWORD length = GetModuleFileNameW(nullptr, executable, MAX_PATH);
    require(length > 0 && length < MAX_PATH, "cannot locate test executable");
    std::filesystem::copy_file(executable, root / "tools" / "ffmpeg.exe",
                               std::filesystem::copy_options::overwrite_existing);
}

void write_avi(const std::filesystem::path& path) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    const char header[12] = {'R', 'I', 'F', 'F', 4, 0, 0, 0, 'A', 'V', 'I', ' '};
    output.write(header, sizeof(header));
    output << "test-video-payload";
    require(static_cast<bool>(output), "test AVI write failed");
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::string value((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    require(static_cast<bool>(input) || input.eof(), "test file read failed");
    return value;
}

void set_checkpoint_phase(const std::filesystem::path& session,
                          const char* phase) {
    const auto path = session / adaptive::kVideoTranscodeCheckpointFilename;
    auto checkpoint = json::parse(read_text(path));
    const auto partial = session / adaptive::kVideoTranscodePartialFilename;
    const auto final = session / adaptive::kVideoTranscodeFinalFilename;
    const auto validated_output = std::filesystem::is_regular_file(partial)
                                      ? partial
                                      : final;
    require(std::filesystem::is_regular_file(validated_output),
            "checkpoint fixture has no MP4 to stamp");
    checkpoint["state"] = phase;
    checkpoint["source_duration_us"] = 2'000'000;
    checkpoint["output_duration_us"] = 2'000'000;
    checkpoint["duration_us"] = 2'000'000;
    checkpoint["black_duration_us"] = 200'000;
    checkpoint["validated_output_size_bytes"] =
        std::filesystem::file_size(validated_output);
    checkpoint["validated_output_write_time_ticks"] = static_cast<std::int64_t>(
        std::filesystem::last_write_time(validated_output).time_since_epoch().count());
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output << checkpoint.dump(2) << '\n';
    require(static_cast<bool>(output), "checkpoint fixture write failed");
}

adaptive::VideoTranscodeStatus wait_for_terminal(adaptive::VideoTranscoder& transcoder) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    adaptive::VideoTranscodeStatus status;
    while (std::chrono::steady_clock::now() < deadline) {
        status = transcoder.poll();
        if (status.finished || status.failed) return status;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    throw std::runtime_error("video transcoder did not reach a terminal state");
}

adaptive::VideoTranscodeStatus wait_for_phase(
    adaptive::VideoTranscoder& transcoder,
    adaptive::VideoTranscodePhase expected) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    adaptive::VideoTranscodeStatus status;
    while (std::chrono::steady_clock::now() < deadline) {
        status = transcoder.poll();
        if (status.phase == expected && status.running) return status;
        if (status.finished || status.failed) {
            throw std::runtime_error("video transcoder terminated before the expected phase");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    throw std::runtime_error("video transcoder did not reach the expected phase");
}

void set_child_mode(const char* mode) {
    SetEnvironmentVariableA(kChildEnvironment, "1");
    SetEnvironmentVariableA(kModeEnvironment, mode);
}

void clear_child_mode() {
    SetEnvironmentVariableA(kChildEnvironment, nullptr);
    SetEnvironmentVariableA(kModeEnvironment, nullptr);
}

void leave_interrupted_validation_checkpoint(
    const std::filesystem::path& root,
    const std::filesystem::path& session) {
    set_child_mode("hang_validation");
    adaptive::VideoTranscoder interrupted;
    std::string error;
    require(interrupted.start_or_resume({}, root, session, &error),
            "checkpoint fixture did not start: " + error);
    (void)wait_for_phase(interrupted, adaptive::VideoTranscodePhase::Validating);
    interrupted.interrupt();
}

void test_success_and_idempotent_resume(const std::filesystem::path& root) {
    const auto session = root / "sessions" / "success";
    std::filesystem::create_directories(session);
    const auto source = session / "screen_recording.avi";
    write_avi(source);
    set_child_mode("normal");

    adaptive::VideoTranscoder transcoder;
    std::string error;
    require(transcoder.start_or_resume({}, root, session, &error), "transcode did not start: " + error);
    const auto result = wait_for_terminal(transcoder);
    require(result.phase == adaptive::VideoTranscodePhase::Completed && !result.failed &&
                result.source_deleted && result.source_duration_us == 2'000'000 &&
                result.output_duration_us == 2'000'000 &&
                result.duration_us == result.output_duration_us &&
                result.black_duration_us == 200'000,
            "successful transcode returned an incorrect result");
    require(!std::filesystem::exists(source), "verified source was not deleted");
    require(std::filesystem::is_regular_file(session / adaptive::kVideoTranscodeFinalFilename),
            "final MP4 was not atomically published");
    require(!std::filesystem::exists(session / adaptive::kVideoTranscodePartialFilename),
            "partial MP4 remained after commit");
    const auto arguments = read_text(session / adaptive::kVideoTranscodeLogFilename);
    require(arguments.find("min(iw,960)") != std::string::npos &&
                arguments.find("fps=10") != std::string::npos &&
                arguments.find("800k") != std::string::npos &&
                arguments.find("yuv420p") != std::string::npos,
            "transcode profile was not passed to FFmpeg");
    const auto checkpoint = json::parse(
        read_text(session / adaptive::kVideoTranscodeCheckpointFilename));
    require(checkpoint.at("schema_version").get<int>() ==
                adaptive::kVideoTranscodeCheckpointSchemaVersion &&
                checkpoint.at("source_duration_us").get<std::int64_t>() == 2'000'000 &&
                checkpoint.at("output_duration_us").get<std::int64_t>() == 2'000'000 &&
                checkpoint.at("duration_us").get<std::int64_t>() == 2'000'000,
            "checkpoint did not persist the source and output durations");

    adaptive::VideoTranscoder repeated;
    require(repeated.start_or_resume({}, root, session, &error),
            "completed checkpoint was not accepted: " + error);
    const auto repeated_status = repeated.status();
    require(repeated_status.phase == adaptive::VideoTranscodePhase::Completed &&
                repeated_status.resumed && !repeated_status.running,
            "completed checkpoint started duplicate work");
    clear_child_mode();
}

void test_duration_tolerance_boundary_is_accepted(const std::filesystem::path& root) {
    const auto session = root / "sessions" / "duration-boundary";
    std::filesystem::create_directories(session);
    const auto source = session / "screen_recording.avi";
    write_avi(source);
    set_child_mode("duration_boundary");

    adaptive::VideoTranscoder transcoder;
    std::string error;
    require(transcoder.start_or_resume({}, root, session, &error),
            "duration-boundary test did not start: " + error);
    const auto result = wait_for_terminal(transcoder);
    require(result.phase == adaptive::VideoTranscodePhase::Completed && !result.failed &&
                result.source_duration_us == 300'000'000 &&
                result.output_duration_us == 303'000'000,
            "duration at the one-percent tolerance boundary was rejected");
    require(!std::filesystem::exists(source),
            "accepted duration-boundary source was not deleted");
    clear_child_mode();
}

void test_duration_mismatch_preserves_source(const std::filesystem::path& root) {
    const auto session = root / "sessions" / "duration-mismatch";
    std::filesystem::create_directories(session);
    const auto source = session / "screen_recording.avi";
    write_avi(source);
    set_child_mode("duration_mismatch");

    adaptive::VideoTranscoder transcoder;
    std::string error;
    require(transcoder.start_or_resume({}, root, session, &error),
            "duration-mismatch test did not start: " + error);
    const auto result = wait_for_terminal(transcoder);
    require(result.phase == adaptive::VideoTranscodePhase::Failed && result.failed &&
                result.source_duration_us == 300'000'000 &&
                result.output_duration_us == 303'000'001 &&
                result.error.find("duration mismatch") != std::string::npos,
            "duration outside the one-percent tolerance was not rejected");
    require(std::filesystem::is_regular_file(source),
            "duration mismatch deleted the native source");
    require(!std::filesystem::exists(session / adaptive::kVideoTranscodeFinalFilename),
            "duration-mismatched MP4 was published");
    const auto checkpoint = json::parse(
        read_text(session / adaptive::kVideoTranscodeCheckpointFilename));
    require(checkpoint.at("state").get<std::string>() == "failed" &&
                checkpoint.at("source_duration_us").get<std::int64_t>() == 300'000'000 &&
                checkpoint.at("output_duration_us").get<std::int64_t>() == 303'000'001,
            "duration mismatch was not durably recorded");
    clear_child_mode();
}

void test_all_black_preserves_source(const std::filesystem::path& root) {
    const auto session = root / "sessions" / "all-black";
    std::filesystem::create_directories(session);
    const auto source = session / "screen_recording.avi";
    write_avi(source);
    set_child_mode("all_black");

    adaptive::VideoTranscoder transcoder;
    std::string error;
    require(transcoder.start_or_resume({}, root, session, &error), "black test did not start: " + error);
    const auto result = wait_for_terminal(transcoder);
    require(result.phase == adaptive::VideoTranscodePhase::Failed && result.failed &&
                result.error.find("entirely black") != std::string::npos,
            "all-black output was not rejected");
    require(std::filesystem::is_regular_file(source), "all-black failure deleted the source");
    require(!std::filesystem::exists(session / adaptive::kVideoTranscodeFinalFilename),
            "all-black output was published");
    clear_child_mode();
}

void test_interrupted_transcode_resumes(const std::filesystem::path& root) {
    const auto session = root / "sessions" / "resume";
    std::filesystem::create_directories(session);
    const auto source = session / "screen_recording.mov";
    {
        std::ofstream output(source, std::ios::binary | std::ios::trunc);
        const unsigned char header[12] = {0, 0, 0, 12, 'f', 't', 'y', 'p', 'q', 't', ' ', ' '};
        output.write(reinterpret_cast<const char*>(header), sizeof(header));
    }
    set_child_mode("hang_transcode");
    {
        adaptive::VideoTranscoder interrupted;
        std::string error;
        require(interrupted.start_or_resume({}, root, session, &error),
                "interrupt test did not start: " + error);
        (void)wait_for_phase(interrupted, adaptive::VideoTranscodePhase::Transcoding);
        interrupted.interrupt();
    }

    set_child_mode("normal");
    adaptive::VideoTranscoder resumed;
    std::string error;
    require(resumed.start_or_resume({}, root, session, &error), "resume failed: " + error);
    require(resumed.status().resumed, "resumed job was not identified as such");
    const auto result = wait_for_terminal(resumed);
    require(result.phase == adaptive::VideoTranscodePhase::Completed &&
                !std::filesystem::exists(source),
            "interrupted transcode did not complete after restart");
    clear_child_mode();
}

void test_interrupted_validation_resumes(const std::filesystem::path& root) {
    const auto session = root / "sessions" / "resume-validation";
    std::filesystem::create_directories(session);
    const auto source = session / "screen_recording.avi";
    write_avi(source);
    set_child_mode("hang_validation");
    {
        adaptive::VideoTranscoder interrupted;
        std::string error;
        require(interrupted.start_or_resume({}, root, session, &error),
                "validation interrupt test did not start: " + error);
        (void)wait_for_phase(interrupted, adaptive::VideoTranscodePhase::Validating);
        interrupted.interrupt();
    }

    set_child_mode("normal");
    adaptive::VideoTranscoder resumed;
    std::string error;
    require(resumed.start_or_resume({}, root, session, &error),
            "validation resume failed: " + error);
    const auto result = wait_for_terminal(resumed);
    require(result.phase == adaptive::VideoTranscodePhase::Completed &&
                result.resumed && !std::filesystem::exists(source),
            "interrupted validation did not complete after restart");
    clear_child_mode();
}

void test_ready_checkpoint_revalidates_partial(const std::filesystem::path& root) {
    const auto session = root / "sessions" / "resume-ready-corrupt";
    std::filesystem::create_directories(session);
    const auto source = session / "screen_recording.avi";
    write_avi(source);
    leave_interrupted_validation_checkpoint(root, session);
    set_checkpoint_phase(session, "ready_to_commit");
    {
        std::ofstream truncated(session / adaptive::kVideoTranscodePartialFilename,
                                std::ios::binary | std::ios::trunc);
        truncated << "truncated";
        require(static_cast<bool>(truncated), "could not truncate partial MP4 fixture");
    }

    set_child_mode("validation_fail");
    adaptive::VideoTranscoder resumed;
    std::string error;
    require(resumed.start_or_resume({}, root, session, &error),
            "ready checkpoint resume did not start validation: " + error);
    require(resumed.status().phase == adaptive::VideoTranscodePhase::Validating &&
                resumed.status().running,
            "ready checkpoint bypassed validation on resume");
    const auto result = wait_for_terminal(resumed);
    require(result.phase == adaptive::VideoTranscodePhase::Failed && result.failed,
            "truncated ready-to-commit MP4 was accepted");
    require(std::filesystem::is_regular_file(source),
            "ready checkpoint failure deleted the native source");
    require(!std::filesystem::exists(session / adaptive::kVideoTranscodeFinalFilename),
            "truncated ready-to-commit MP4 was published");
    require(read_text(session / adaptive::kVideoValidationLogFilename)
                    .find("blackdetect") != std::string::npos,
            "ready checkpoint did not invoke full output validation");
    clear_child_mode();
}

void test_output_committed_checkpoint_revalidates_final(
    const std::filesystem::path& root) {
    const auto session = root / "sessions" / "resume-committed-replaced";
    std::filesystem::create_directories(session);
    const auto source = session / "screen_recording.avi";
    write_avi(source);
    leave_interrupted_validation_checkpoint(root, session);
    const auto partial = session / adaptive::kVideoTranscodePartialFilename;
    const auto final = session / adaptive::kVideoTranscodeFinalFilename;
    std::filesystem::rename(partial, final);
    set_checkpoint_phase(session, "output_committed");
    {
        std::ofstream replacement(final, std::ios::binary | std::ios::app);
        replacement << "replacement-payload";
        require(static_cast<bool>(replacement), "could not replace final MP4 fixture");
    }

    set_child_mode("normal");
    adaptive::VideoTranscoder resumed;
    std::string error;
    require(resumed.start_or_resume({}, root, session, &error),
            "committed checkpoint resume did not start validation: " + error);
    require(resumed.status().phase == adaptive::VideoTranscodePhase::Validating &&
                resumed.status().running,
            "committed checkpoint bypassed validation on resume");
    const auto result = wait_for_terminal(resumed);
    require(result.phase == adaptive::VideoTranscodePhase::Failed && result.failed &&
                result.error.find("changed after its previous validation") !=
                    std::string::npos,
            "replaced committed MP4 was accepted");
    require(std::filesystem::is_regular_file(source),
            "committed checkpoint failure deleted the native source");
    require(std::filesystem::is_regular_file(final),
            "failed committed output validation removed its evidence");
    require(read_text(session / adaptive::kVideoValidationLogFilename)
                    .find("blackdetect") != std::string::npos,
            "committed checkpoint did not invoke full output validation");
    clear_child_mode();
}

void test_session_lock_rejects_second_instance(const std::filesystem::path& root) {
    const auto session = root / "sessions" / "exclusive-lock";
    std::filesystem::create_directories(session);
    const auto source = session / "screen_recording.avi";
    write_avi(source);
    set_child_mode("hang");

    adaptive::VideoTranscoder owner;
    std::string error;
    require(owner.start_or_resume({}, root, session, &error),
            "lock owner did not start: " + error);

    adaptive::VideoTranscoder contender;
    error.clear();
    require(!contender.start_or_resume({}, root, session, &error) &&
                error == "already_processing",
            "second instance was not rejected with already_processing");
    require(owner.status().running, "lock contention disturbed the owner");

    owner.interrupt();
    set_child_mode("normal");
    adaptive::VideoTranscoder resumed;
    error.clear();
    require(resumed.start_or_resume({}, root, session, &error),
            "released session lock could not be reacquired: " + error);
    const auto result = wait_for_terminal(resumed);
    require(result.phase == adaptive::VideoTranscodePhase::Completed &&
                !std::filesystem::exists(source),
            "job did not finish after lock owner interruption");
    require(!std::filesystem::exists(session / adaptive::kVideoTranscodeLockFilename),
            "completed job left its lock filename behind");
    clear_child_mode();
}

void test_ambiguous_source_is_rejected(const std::filesystem::path& root) {
    const auto session = root / "sessions" / "ambiguous";
    std::filesystem::create_directories(session);
    write_avi(session / "first.avi");
    write_avi(session / "second.avi");
    adaptive::VideoTranscoder transcoder;
    std::string error;
    require(!transcoder.start_or_resume({}, root, session, &error) &&
                error.find("exactly one") != std::string::npos,
            "ambiguous native video inputs were accepted");
    require(std::filesystem::is_regular_file(session / "first.avi") &&
                std::filesystem::is_regular_file(session / "second.avi"),
            "ambiguous input rejection modified a source");
}

}  // namespace

int main(int argc, char** argv) {
    if (std::getenv(kChildEnvironment) != nullptr) return run_fake_ffmpeg(argc, argv);
    try {
        const auto root = test_root();
        install_fake_ffmpeg(root);
        test_success_and_idempotent_resume(root);
        test_duration_tolerance_boundary_is_accepted(root);
        test_duration_mismatch_preserves_source(root);
        test_all_black_preserves_source(root);
        test_interrupted_transcode_resumes(root);
        test_interrupted_validation_resumes(root);
        test_ready_checkpoint_revalidates_partial(root);
        test_output_committed_checkpoint_revalidates_final(root);
        test_session_lock_rejects_second_instance(root);
        test_ambiguous_source_is_rejected(root);
        std::filesystem::remove_all(root);
        std::cout << "VideoTranscoder tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        clear_child_mode();
        std::cerr << "VideoTranscoder test failure: " << error.what() << '\n';
        return 1;
    }
}
