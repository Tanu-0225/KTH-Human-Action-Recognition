function cfg = improved_config()
%IMPROVED_CONFIG Settings for the improved, motion-based version.
%   Shares the dataset location, class list and train/test split with the
%   original reconstruction (kth_config.m one folder up).

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..'));
cfg = kth_config();

% Space-time interest points (3D Harris, Laptev & Lindeberg 2003)
cfg.sigma = 2;           % spatial scale of the detector, in pixels
cfg.tau = 1.5;           % temporal scale, in frames
cfg.s = 2;               % integration scale = sqrt(s) * detection scale
cfg.k = 0.005;           % Harris sensitivity for the 3D version
cfg.minResponse = 1e-13; % ignore weak responses (noise on static background)
cfg.pointsPer100 = 80;   % at most this many points per 100 frames
cfg.chunk = 100;         % frames processed at once, to limit memory

% Descriptor: HOG (appearance) + HOF (motion) around each point
cfg.halfXY = 12;         % patch is 25 x 25 pixels ...
cfg.halfT = 6;           % ... by 13 frames
cfg.cells = [3 3 2];     % grid of cells in x, y, t
cfg.hogBins = 4;
cfg.hofBins = 4;         % plus one extra "no motion" bin

% Bag of words
cfg.vocabSize = 1000;
cfg.vocabSamples = 100000;

% Generated files
cfg.stipCache = fullfile(here, 'STIPFeatures.mat');
cfg.bowFile = fullfile(here, 'BoWModel.mat');
cfg.resultsDir = fullfile(here, 'results');
end
