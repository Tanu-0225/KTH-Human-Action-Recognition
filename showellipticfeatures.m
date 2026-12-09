function showellipticfeatures(pos, color)
%SHOWELLIPTICFEATURES Draw interest points on the current axes.
%   pos is the N-by-4 output of STIP; each point is drawn as a circle whose
%   radius grows with the detection scale.
if nargin < 2
    color = [1 1 0];
end
hold on
t = linspace(0, 2 * pi, 24);
for i = 1:size(pos, 1)
    r = 2 * sqrt(pos(i, 3));
    plot(pos(i, 1) + r * cos(t), pos(i, 2) + r * sin(t), 'Color', color, 'LineWidth', 1);
end
hold off
end
