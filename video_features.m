function [feat, frames, points] = video_features(videoFile, cfg)
%VIDEO_FEATURES Per-frame STIP feature vectors for one video.
%   feat = VIDEO_FEATURES(videoFile, cfg) returns a wantedFrames-by-nptsmax
%   matrix. Row i holds the Harris responses of the strongest interest
%   points in frame i, strongest first, zero-padded when a frame has fewer
%   points (the original assumed exactly 40 and could crash).
%
%   [feat, frames, points] also return the resized frames and the point
%   positions, for display.

if nargin < 2
    cfg = kth_config();
end

v = VideoReader(videoFile);
last = min(cfg.frameStart + cfg.wantedFrames - 1, v.NumFrames);
idx = cfg.frameStart:last;

feat = zeros(numel(idx), cfg.nptsmax);
frames = cell(numel(idx), 1);
points = cell(numel(idx), 1);

for i = 1:numel(idx)
    img = imresize(read(v, idx(i)), cfg.frameSize);
    frames{i} = img;
    f1 = il_rgb2gray(double(img));
    [pos, val] = STIP(f1, cfg.kparam, cfg.sxl2, cfg.sxi2, cfg.pointtype, cfg.nptsmax);
    feat(i, 1:numel(val)) = val;
    points{i} = pos;
end
end
