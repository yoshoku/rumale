# frozen_string_literal: true

require 'spec_helper'

RSpec.describe Rumale::Preprocessing::StandardScaler do
  let(:n_samples) { 10 }
  let(:n_features) { 4 }
  let(:samples) { Numo::DFloat.new(n_samples, n_features).rand }

  it 'performs standardization of samples', :aggregate_failures do
    normalizer = described_class.new
    normalized = normalizer.fit_transform(samples)
    mean_err = (normalized.mean(0) - Numo::DFloat.zeros(n_features)).abs.sum
    std_err = (normalized.stddev(0) - Numo::DFloat.ones(n_features)).abs.sum
    expect(mean_err).to be < 1.0e-8
    expect(std_err).to be < 1.0e-8
    expect(normalizer.mean_vec).to be_a(Numo::DFloat)
    expect(normalizer.mean_vec.ndim).to eq(1)
    expect(normalizer.mean_vec.shape[0]).to eq(n_features)
    expect(normalizer.std_vec).to be_a(Numo::DFloat)
    expect(normalizer.std_vec.ndim).to eq(1)
    expect(normalizer.std_vec.shape[0]).to eq(n_features)
  end

  context 'when some features are constant' do
    let(:normalizer) { described_class.new }

    before do
      samples[true, 1] = 5.0
      samples[true, 2] = 0.1 # the calculated standard deviation is not exactly zero.
      samples[true, 3] = 1.0e20 / 7 # the calculated mean is not exactly equal to the value.
    end

    it 'returns zeros for the constant features', :aggregate_failures do
      normalized = normalizer.fit_transform(samples)
      expect(normalized[true, 1..3]).to eq(Numo::DFloat.zeros(n_samples, 3))
      expect(normalized[true, 0].stddev).to be_within(1.0e-8).of(1.0)
      expect(normalizer.mean_vec[1..3].to_a).to eq([5.0, 0.1, 1.0e20 / 7])
      expect(normalizer.std_vec[1..3].to_a).to eq([0.0, 0.0, 0.0])
    end

    it 'only centers the constant features of new samples' do
      normalizer.fit(samples)
      expect(normalizer.transform(samples + 1.0)[true, 1].to_a).to all(eq(1.0))
    end
  end

  it 'returns zeros when fitting a single sample' do
    normalized = described_class.new.fit_transform(samples[0...1, true])
    expect(normalized).to eq(Numo::DFloat.zeros(1, n_features))
  end
end
