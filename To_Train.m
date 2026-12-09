%TO_TRAIN Extract features from the KTH dataset and build TrainFeat.mat.
%
%   1. Extracts STIP features from every KTH video (cached in
%      AllFeatures.mat, so this slow step only runs once).
%   2. Saves the training persons' frames to TrainFeat.mat, using the same
%      variable names as the original project: meas (features, one row
%      per frame) and New_Label (numeric class of each row).

cfg = kth_config();

if isfile(cfg.featureCache)
    fprintf('Using cached features from %s\n', cfg.featureCache);
    load(cfg.featureCache, 'videos');
else
    if ~isfolder(cfg.datasetDir)
        error('KTH dataset not found at %s. See README.md.', cfg.datasetDir);
    end
    videos = struct('file', {}, 'label', {}, 'person', {}, 'scenario', {}, 'feat', {});
    for c = 1:numel(cfg.classes)
        files = dir(fullfile(cfg.datasetDir, cfg.classes{c}, '*.avi'));
        fprintf('%-13s %3d videos\n', cfg.classes{c}, numel(files));
        for j = 1:numel(files)
            % file names look like person01_boxing_d1_uncomp.avi
            tok = regexp(files(j).name, 'person(\d+)_\w+_d(\d)', 'tokens', 'once');
            path = fullfile(files(j).folder, files(j).name);
            videos(end + 1) = struct('file', files(j).name, 'label', c, ...
                'person', str2double(tok{1}), 'scenario', str2double(tok{2}), ...
                'feat', video_features(path, cfg)); %#ok<SAGROW>
        end
    end
    save(cfg.featureCache, 'videos', 'cfg');
    fprintf('Saved features of %d videos to %s\n', numel(videos), cfg.featureCache);
end

% Training set: every frame of every video from the training persons
train = videos(ismember([videos.person], cfg.trainPersons));
meas = vertcat(train.feat);
New_Label = cell2mat(arrayfun(@(t) repmat(t.label, size(t.feat, 1), 1), train(:), 'UniformOutput', false));
classNames = cfg.classNames;
save(cfg.trainFile, 'meas', 'New_Label', 'classNames');
fprintf('TrainFeat.mat: %d frames from %d videos (%d persons)\n', ...
    size(meas, 1), numel(train), numel(cfg.trainPersons));
