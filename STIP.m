function [pos, val, cimg] = STIP(f, kparam, sxl2, sxi2, pointtype, nptsmax)
%STIP Harris interest points in a grayscale frame.
%   [pos, val] = STIP(f, kparam, sxl2, sxi2, pointtype, nptsmax) finds the
%   nptsmax strongest Harris points in image f, using the same signature
%   as the original project.
%
%   f          grayscale image (double)
%   kparam     Harris sensitivity, R = det(M) - k * trace(M)^2
%   sxl2       variance of the Gaussian used before taking derivatives
%   sxi2       variance of the Gaussian that integrates the structure tensor
%   pointtype  1 = corners (R > 0), 2 = edges/saddles (R < 0)
%   nptsmax    maximum number of points returned
%
%   pos   N-by-4, one row per point: [x y sxl2 sxi2]
%   val   N-by-1 Harris response of each point, strongest first
%   cimg  full Harris response image
%
%   Follows the scale-space Harris formulation used in Laptev's
%   interest-point code, on which the original project was based.

f = double(f);

% 1. Smooth, then spatial derivatives
L  = imgaussfilt(f, sqrt(sxl2), 'Padding', 'replicate');
Lx = imfilter(L, [-1 0 1] / 2, 'replicate');
Ly = imfilter(L, [-1; 0; 1] / 2, 'replicate');

% 2. Structure tensor M, integrated over a larger Gaussian window
si  = sqrt(sxi2);
Lxx = imgaussfilt(Lx .^ 2,  si, 'Padding', 'replicate');
Lyy = imgaussfilt(Ly .^ 2,  si, 'Padding', 'replicate');
Lxy = imgaussfilt(Lx .* Ly, si, 'Padding', 'replicate');

% 3. Harris response
cimg = (Lxx .* Lyy - Lxy .^ 2) - kparam * (Lxx + Lyy) .^ 2;

% 4. Local maxima in a 3x3 neighbourhood, away from the image border
if pointtype == 1
    R = cimg;
else
    R = -cimg;
end
isMax = (R == imdilate(R, ones(3))) & (R > 0);
b = ceil(3 * si);
isMax([1:b, end-b+1:end], :) = false;
isMax(:, [1:b, end-b+1:end]) = false;

% 5. Keep the nptsmax strongest
[y, x] = find(isMax);
v = R(isMax);
[v, order] = sort(v, 'descend');
n = min(nptsmax, numel(v));
x = x(order(1:n));
y = y(order(1:n));

pos = [x, y, repmat(sxl2, n, 1), repmat(sxi2, n, 1)];
val = v(1:n);
end
