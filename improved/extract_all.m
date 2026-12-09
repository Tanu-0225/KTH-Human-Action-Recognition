%EXTRACT_ALL Space-time interest points and descriptors for every KTH video.
%   Saves STIPFeatures.mat. Uses a parallel pool if one can be started,
%   which takes the run from about an hour to 10-20 minutes.

cfg = improved_config();
if ~isfolder(cfg.datasetDir)
    error('KTH dataset not found at %s. See ../README.md.', cfg.datasetDir);
end

files = {};
labels = [];
for c = 1:numel(cfg.classes)
    d = dir(fullfile(cfg.datasetDir, cfg.classes{c}, '*.avi'));
    files = [files, fullfile({d.folder}, {d.name})]; %#ok<AGROW>
    labels = [labels, repmat(c, 1, numel(d))]; %#ok<AGROW>
end
n = numel(files);
fprintf('%d videos\n', n);

desc = cell(1, n);
person = zeros(1, n);
for i = 1:n
    tok = regexp(files{i}, 'person(\d+)_', 'tokens', 'once');
    person(i) = str2double(tok{1});
end

tic
parfor i = 1:n
    desc{i} = stip_features(files{i}, cfg);
end
fprintf('Extracted in %.1f minutes, %.0f points per video on average\n', ...
    toc / 60, mean(cellfun(@(d) size(d, 1), desc)));

[~, names] = cellfun(@fileparts, files, 'UniformOutput', false);
save(cfg.stipCache, 'desc', 'labels', 'person', 'names', '-v7.3');
fprintf('Saved %s\n', cfg.stipCache);
