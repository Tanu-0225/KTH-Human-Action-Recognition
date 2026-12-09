function [desc, pts] = stip_features(videoFile, cfg)
%STIP_FEATURES Space-time interest points and HOG/HOF descriptors.
%   [desc, pts] = STIP_FEATURES(videoFile, cfg)
%
%   desc  N-by-D descriptors, one row per interest point
%   pts   N-by-4 [x y t response]
%
%   Points are local maxima of the 3D Harris function
%       H = det(mu) - k * trace(mu)^3
%   where mu is the 3x3 space-time second-moment matrix (Laptev &
%   Lindeberg, 2003). Unlike the original per-frame corners, these fire
%   where the image changes in space AND time, i.e. on moving body parts.
%
%   Each point is described by a histogram of gradient orientations (HOG,
%   how it looks) and of optical-flow directions (HOF, how it moves) over
%   a small space-time grid around it. The optical flow is Lucas-Kanade,
%   computed from the same second-moment matrix, so it costs almost nothing.

if nargin < 2
    cfg = improved_config();
end

v = VideoReader(videoFile);
raw = read(v);                              % H x W x 3 x T, uint8
T = size(raw, 4);
V = zeros(size(raw, 1), size(raw, 2), T, 'single');
for t = 1:T
    V(:, :, t) = single(il_rgb2gray(double(raw(:, :, :, t)))) / 255;
end
clear raw

si = sqrt(cfg.s) * cfg.sigma;
ti = sqrt(cfg.s) * cfg.tau;
pad = ceil(3 * max(cfg.tau, ti)) + cfg.halfT + 2;
maxPerChunk = round(cfg.pointsPer100 * cfg.chunk / 100);

desc = {};
pts = {};
for t0 = 1:cfg.chunk:T
    t1 = min(t0 + cfg.chunk - 1, T);
    a = max(1, t0 - pad);
    b = min(T, t1 + pad);
    if b - a < 2 * cfg.halfT + 2
        continue
    end
    [H, G] = harris3d(V(:, :, a:b), cfg, si, ti);

    % local maxima inside this chunk's own frames, away from the edges
    isMax = H == imdilate(H, true(5, 5, 5)) & H > cfg.minResponse;
    isMax([1:cfg.halfXY, end-cfg.halfXY+1:end], :, :) = false;
    isMax(:, [1:cfg.halfXY, end-cfg.halfXY+1:end], :) = false;
    core = false(1, 1, b - a + 1);
    core((t0 - a + 1):(t1 - a + 1)) = true;
    core(1:cfg.halfT) = false;
    core(end-cfg.halfT+1:end) = false;
    isMax = isMax & core;

    idx = find(isMax);
    [val, order] = sort(H(idx), 'descend');
    idx = idx(order(1:min(maxPerChunk, numel(idx))));
    val = val(1:numel(idx));
    if isempty(idx)
        continue
    end
    [y, x, tt] = ind2sub(size(H), idx);

    d = zeros(numel(idx), descriptor_length(cfg), 'single');
    for i = 1:numel(idx)
        d(i, :) = describe(G, x(i), y(i), tt(i), cfg);
    end
    desc{end + 1} = d; %#ok<AGROW>
    pts{end + 1} = [x, y, tt + a - 1, double(val)]; %#ok<AGROW>
end
desc = vertcat(desc{:});
pts = vertcat(pts{:});
if isempty(desc)
    desc = zeros(0, descriptor_length(cfg), 'single');
    pts = zeros(0, 4);
end
end


function [H, G] = harris3d(V, cfg, si, ti)
% 3D Harris response, plus the gradient and flow fields for the descriptor.
L = imgaussfilt3(V, [cfg.sigma, cfg.sigma, cfg.tau]);
[Lx, Ly, Lt] = gradient(L);
smooth = @(A) imgaussfilt3(A, [si, si, ti]);
xx = smooth(Lx .* Lx);  yy = smooth(Ly .* Ly);  tt = smooth(Lt .* Lt);
xy = smooth(Lx .* Ly);  xt = smooth(Lx .* Lt);  yt = smooth(Ly .* Lt);

detM = xx .* (yy .* tt - yt .^ 2) - xy .* (xy .* tt - yt .* xt) + xt .* (xy .* yt - yy .* xt);
H = detM - cfg.k * (xx + yy + tt) .^ 3;

% Lucas-Kanade optical flow: [xx xy; xy yy] [u; v] = -[xt; yt]
D = xx .* yy - xy .^ 2;
D(abs(D) < 1e-12) = Inf;
G.u = -(yy .* xt - xy .* yt) ./ D;
G.v = -(xx .* yt - xy .* xt) ./ D;
G.gx = Lx;
G.gy = Ly;
end


function n = descriptor_length(cfg)
n = prod(cfg.cells) * (cfg.hogBins + cfg.hofBins + 1);
end


function d = describe(G, x, y, t, cfg)
% HOG and HOF histograms on a cells(1) x cells(2) x cells(3) grid.
xs = x - cfg.halfXY : x + cfg.halfXY;
ys = y - cfg.halfXY : y + cfg.halfXY;
ts = max(1, t - cfg.halfT) : min(size(G.gx, 3), t + cfg.halfT);

gx = G.gx(ys, xs, ts);  gy = G.gy(ys, xs, ts);
u = G.u(ys, xs, ts);    v = G.v(ys, xs, ts);

% which cell each voxel belongs to
cy = ceil((1:numel(ys))' / numel(ys) * cfg.cells(2));
cx = ceil((1:numel(xs)) / numel(xs) * cfg.cells(1));
ct = ceil(reshape(1:numel(ts), 1, 1, []) / numel(ts) * cfg.cells(3));
cell = sub2ind(cfg.cells([2 1 3]), cy .* ones(size(gx)), cx .* ones(size(gx)), ct .* ones(size(gx)));
nCells = prod(cfg.cells);

% HOG: unsigned gradient orientation, weighted by gradient magnitude
mag = hypot(gx, gy);
ang = mod(atan2(gy, gx), pi);
bin = min(cfg.hogBins, floor(ang / pi * cfg.hogBins) + 1);
hog = accumarray([cell(:), bin(:)], double(mag(:)), [nCells, cfg.hogBins]);

% HOF: signed flow direction weighted by speed, plus a "no motion" bin
speed = hypot(u, v);
moving = speed > 0.1;
fang = mod(atan2(v, u), 2 * pi);
fbin = min(cfg.hofBins, floor(fang / (2 * pi) * cfg.hofBins) + 1);
fbin(~moving) = cfg.hofBins + 1;
w = double(min(speed, 3));
w(~moving) = 1;
hof = accumarray([cell(:), fbin(:)], w(:), [nCells, cfg.hofBins + 1]);

hog = hog(:)' / max(norm(hog(:)), eps);
hof = hof(:)' / max(norm(hof(:)), eps);
d = single([hog, hof]);
end
