function run_neuroscan_batch(eeglab_root, repo_root, input_mat, output_dir)
% run_neuroscan_batch() - Headless MATLAB batch runner for neuroscanio parity tests.

set(0, 'DefaultFigureVisible', 'off');
addpath(eeglab_root);
eeglab('nogui');
addpath(repo_root, '-begin');

canon_repo = canonical_dir(repo_root);
for fn = {'loadcnt', 'pop_loadcnt', 'loadeeg', 'pop_loadeeg', 'eegplugin_neuroscanio'}
  resolved = which(fn{1});
  assert(~isempty(resolved), 'Function %s not found on MATLAB path.', fn{1});
  resolved_dir = canonical_dir(fileparts(resolved));
  assert(strcmp(resolved_dir, canon_repo), ...
    'which(%s) resolved to %s instead of %s', fn{1}, resolved_dir, canon_repo);
end

loaded = load(input_mat, 'jobs');
jobs = loaded.jobs;
if ~exist(output_dir, 'dir')
  mkdir(output_dir);
end

for idx = 1:numel(jobs)
  if iscell(jobs)
    job = jobs{idx};
  else
    job = jobs(idx);
  end
  fn = char(job.func);
  args = normalize_args(job.args);
  res = execute_job(fn, args);
  out_file = fullfile(output_dir, sprintf('res_%04d.mat', idx));
  save(out_file, '-struct', 'res', '-v7');
end

end

function p = canonical_dir(raw_path)
p = char(java.io.File(raw_path).getCanonicalPath());
end

function args = normalize_args(raw_args)
if isempty(raw_args)
  args = {};
elseif iscell(raw_args)
  args = reshape(raw_args, 1, []);
else
  args = {raw_args};
end
for k = 1:numel(args)
  if isstring(args{k}) && isscalar(args{k})
    args{k} = char(args{k});
  end
end
end

function res = execute_job(fn, args)
res = struct();
orig_pwd = pwd;
cleanup_pwd = [];
for k = 1:(numel(args) - 1)
  if ischar(args{k}) && strcmpi(args{k}, 'memmapfile') && ischar(args{k + 1}) && ~isempty(args{k + 1})
    [fdt_dir, ~, ~] = fileparts(args{k + 1});
    if ~isempty(fdt_dir) && exist(fdt_dir, 'dir')
      cd(fdt_dir);
      cleanup_pwd = onCleanup(@() cd(orig_pwd));
    end
    break;
  end
end
switch fn
  case 'loadcnt_error'
    res.identifier = '';
    res.message = '';
    try
      loadcnt(args{:});
    catch err
      res.identifier = err.identifier;
      res.message = err.message;
    end

  case 'loadcnt'
    [cnt, ~] = loadcnt(args{:});
    if ischar(cnt.data)
      res.is_memmap = true;
      res.memmapfile = cnt.data;
      res.memmapfile_exists = isfile(cnt.data);
      fid = fopen(cnt.data, 'r', 'ieee-le');
      assert(fid >= 0, 'Failed to open memmapfile %s', cnt.data);
      cleanup_fid = onCleanup(@() fclose(fid));
      res.data = fread(fid, [double(cnt.header.nchannels), double(cnt.ldnsamples)], '*single');
      clear cleanup_fid;
    else
      res.is_memmap = false;
      res.memmapfile = '';
      res.memmapfile_exists = false;
      res.data = cnt.data;
    end
    res.header = struct( ...
      'rate', double(cnt.header.rate), ...
      'nchannels', double(cnt.header.nchannels), ...
      'numsamples', double(cnt.header.numsamples), ...
      'channeloffset', double(cnt.header.channeloffset));
    res.ldnsamples = double(cnt.ldnsamples);
    res.dataformat = char(cnt.dataformat);
    res.electloc = cnt.electloc;
    res.labels = arrayfun(@(el) deblank(char(el.lab)), cnt.electloc, 'UniformOutput', false);
    res.event = cnt.event;
    res.Teeg = cnt.Teeg;
    res.tag = double(cnt.tag);

  case 'pop_loadcnt'
    [EEG, com] = pop_loadcnt(args{:});
    res = pack_eeg(EEG, com);
    res.memmapfile_exists = false;
    for k = 1:(numel(args) - 1)
      if ischar(args{k}) && strcmpi(args{k}, 'memmapfile') && ischar(args{k + 1})
        res.memmapfile_exists = isfile(args{k + 1});
      end
    end

  case 'loadeeg'
    [signal, accept, typeeeg, rt, response, chan_names, pnts, nsweeps, rate, xmin, xmax] = ...
      loadeeg(args{:});
    res.signal = double(signal);
    if nsweeps > 0
      res.accept = double(accept);
      res.types = double(typeeeg);
      res.rt = double(rt);
      res.response = double(response);
    else
      res.accept = zeros(1, 0);
      res.types = zeros(1, 0);
      res.rt = zeros(1, 0);
      res.response = zeros(1, 0);
    end
    n_ch = size(chan_names, 1);
    names = cell(1, n_ch);
    for k = 1:n_ch
      s = char(chan_names(k, :));
      nul = find(s == 0, 1);
      if ~isempty(nul)
        s = s(1:nul - 1);
      end
      names{k} = deblank(s);
    end
    res.names = names;
    res.points = double(pnts);
    res.sweeps = double(nsweeps);
    res.srate = double(rate);
    res.xmin = double(xmin);
    res.xmax = double(xmax);

  case 'pop_loadeeg'
    [EEG, com] = pop_loadeeg(args{:});
    res = pack_eeg(EEG, com);

  otherwise
    error('Unknown neuroscanio function: %s', fn);
end
end

function res = pack_eeg(EEG, com)
res = struct();
if ~isnumeric(EEG.data)
  res.data = single(EEG.data(:, :, :));
else
  res.data = EEG.data;
end
res.srate = double(EEG.srate);
res.nbchan = double(EEG.nbchan);
res.pnts = double(EEG.pnts);
res.trials = double(EEG.trials);
res.xmin = double(EEG.xmin);
res.xmax = double(EEG.xmax);
res.times = double(EEG.times);
res.setname = char(EEG.setname);
res.filename = char(EEG.filename);
res.filepath = char(EEG.filepath);
res.chanlocs = EEG.chanlocs;
res.event = EEG.event;
res.urevent = EEG.urevent;
res.command = char(com);
end
