%COMPARE_PROTOCOLS Same classifier, three ways of choosing the test data.
%
%   Shows how much the accuracy depends on what the classifier has already
%   seen. Run To_Train first (it builds the feature cache).
%
%   1. Unseen people  - standard KTH split by person (what performance.m does)
%   2. Seen people    - videos split at random, so the same people (in other
%                       videos) appear in both training and test
%   3. Seen videos    - frames split at random, so other frames of the very
%                       same video are in the training set

cfg = kth_config();
load(cfg.featureCache, 'videos');
rng(42);
labels = [videos.label];

% 1. Unseen people
isTest = ismember([videos.person], cfg.testPersons);
[acc(1), facc(1)] = evaluate(videos(~isTest), videos(isTest), cfg);

% 2. Seen people, unseen videos: random 2/3 - 1/3 split of videos, per class
isTest = false(size(videos));
for c = 1:numel(cfg.classes)
    idx = find(labels == c);
    idx = idx(randperm(numel(idx)));
    isTest(idx(1:round(numel(idx) / 3))) = true;
end
[acc(2), facc(2)] = evaluate(videos(~isTest), videos(isTest), cfg);

% 3. Seen videos: every video split into frames, 2/3 train, 1/3 test
X = vertcat(videos.feat);
Y = cell2mat(arrayfun(@(v) repmat(v.label, size(v.feat, 1), 1), videos(:), 'UniformOutput', false));
isTestFrame = rand(size(Y)) < 1 / 3;
md = fitcknn(X(~isTestFrame, :), Y(~isTestFrame), 'NumNeighbors', cfg.numNeighbors);
facc(3) = mean(predict(md, X(isTestFrame, :)) == Y(isTestFrame));
acc(3) = NaN;   % videos are split up, so there is no per-video vote

names = {'1. Unseen people (standard KTH split)', '2. Seen people, unseen videos', '3. Seen videos (random frames)'};
lines = cell(numel(names), 1);
for i = 1:numel(names)
    if isnan(acc(i))
        lines{i} = sprintf('%-40s frame %5.1f%%', names{i}, 100 * facc(i));
    else
        lines{i} = sprintf('%-40s frame %5.1f%%   video %5.1f%%', names{i}, 100 * facc(i), 100 * acc(i));
    end
    fprintf('%s\n', lines{i});
end
writelines(lines, fullfile(cfg.resultsDir, 'protocols.txt'));


function [videoAcc, frameAcc] = evaluate(train, test, cfg)
X = vertcat(train.feat);
Y = cell2mat(arrayfun(@(v) repmat(v.label, size(v.feat, 1), 1), train(:), 'UniformOutput', false));
md = fitcknn(X, Y, 'NumNeighbors', cfg.numNeighbors);
correctVideos = 0;
correctFrames = 0;
nFrames = 0;
for i = 1:numel(test)
    p = predict(md, test(i).feat);
    correctVideos = correctVideos + (mode(p) == test(i).label);
    correctFrames = correctFrames + sum(p == test(i).label);
    nFrames = nFrames + numel(p);
end
videoAcc = correctVideos / numel(test);
frameAcc = correctFrames / nFrames;
end
