function action = Recognize(videoFile)
%RECOGNIZE Recognise the action in one video.
%   Recognize            asks for a video file, shows its frames and
%                        interest points, and pops up the predicted action.
%   action = Recognize(videoFile)  classifies a given file, no dialogs.
%
%   Restored from the appendix of the 2021 project report, with two fixes:
%   the video's label is now the majority vote over its frames (the
%   original compared all 30 frame labels at once in its if-statement),
%   and only the six KTH actions are listed (the original also had
%   "Cycling" and "Surfing", which KTH does not contain).

cfg = kth_config();
interactive = nargin < 1;

if interactive
    [filename, pathname] = uigetfile({'*.avi;*.mp4', 'Video files'}, 'Select A Video File');
    if isequal(filename, 0)
        action = '';
        return
    end
    videoFile = fullfile(pathname, filename);
    implay(videoFile);
    pause(3);
end

if ~isfile(cfg.trainFile)
    error('TrainFeat.mat not found. Run To_Train first.');
end

% Interest-point features for each frame
[Test_Feat, frames, points] = video_features(videoFile, cfg);

if interactive
    figure(1), clf
    for i = 1:numel(frames)
        subplot(5, 6, i), imshow(frames{i}), title(sprintf('%d', i))
    end
    figure(2), clf
    mid = ceil(numel(frames) / 2);
    imshow(frames{mid}), title('Feature points', 'FontSize', 12)
    showellipticfeatures(points{mid}, [1 1 0]);
end

% Use KNN to classify every frame, then vote
load(cfg.trainFile, 'meas', 'New_Label');
md1 = fitcknn(meas, New_Label, 'NumNeighbors', cfg.numNeighbors);
frameTypes = predict(md1, Test_Feat);
Type = mode(frameTypes);
action = cfg.classNames{Type};

share = 100 * mean(frameTypes == Type);
fprintf('%s  (%.0f%% of frames agreed)\n', action, share);
if interactive
    helpdlg(action, 'Recognised action');
end
end
