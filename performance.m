%PERFORMANCE Accuracy on the KTH test persons.
%
%   Run To_Train first. Each test video is classified the same way as in
%   Recognize: KNN labels every frame, and the video gets the label most
%   frames voted for. Prints frame-level and video-level accuracy and saves
%   a confusion matrix to results/.

cfg = kth_config();
load(cfg.featureCache, 'videos');
load(cfg.trainFile, 'meas', 'New_Label');

md1 = fitcknn(meas, New_Label, 'NumNeighbors', cfg.numNeighbors);

test = videos(ismember([videos.person], cfg.testPersons));
truth = [test.label]';
pred = zeros(numel(test), 1);
frameCorrect = 0;
frameTotal = 0;
for i = 1:numel(test)
    frameLabels = predict(md1, test(i).feat);
    pred(i) = mode(frameLabels);
    frameCorrect = frameCorrect + sum(frameLabels == test(i).label);
    frameTotal = frameTotal + numel(frameLabels);
end

frameAcc = frameCorrect / frameTotal;
videoAcc = mean(pred == truth);
fprintf('Test persons: %s\n', mat2str(cfg.testPersons));
fprintf('Frame-level accuracy: %.1f%%  (%d frames)\n', 100 * frameAcc, frameTotal);
fprintf('Video-level accuracy: %.1f%%  (%d videos)\n', 100 * videoAcc, numel(test));

names = categorical(cfg.classNames(truth), cfg.classNames);
guess = categorical(cfg.classNames(pred), cfg.classNames);
if ~isfolder(cfg.resultsDir)
    mkdir(cfg.resultsDir);
end
fig = figure('Visible', 'off', 'Position', [100 100 700 560]);
confusionchart(names, guess, 'Title', sprintf('KTH test set, video-level accuracy %.1f%%', 100 * videoAcc), ...
    'RowSummary', 'row-normalized');
exportgraphics(fig, fullfile(cfg.resultsDir, 'confusion_matrix.png'), 'Resolution', 150);
close(fig);

fid = fopen(fullfile(cfg.resultsDir, 'accuracy.txt'), 'w');
fprintf(fid, 'k = %d nearest neighbour(s), %d frames per video\n', cfg.numNeighbors, cfg.wantedFrames);
fprintf(fid, 'Frame-level accuracy: %.1f%% (%d frames)\n', 100 * frameAcc, frameTotal);
fprintf(fid, 'Video-level accuracy: %.1f%% (%d videos)\n', 100 * videoAcc, numel(test));
fclose(fid);
fprintf('Saved results to %s\n', cfg.resultsDir);
