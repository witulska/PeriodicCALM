from examples.utils import generate_oscillator_data, generate_par_data


def test_example_generators_are_reproducible():
    first = generate_par_data(n_samples=120, seed=11)
    second = generate_par_data(n_samples=120, seed=11)

    assert (first.clean == second.clean).all()
    assert (first.contaminated == second.contaminated).all()
    assert (first.labels == second.labels).all()


def test_both_generators_return_aligned_arrays():
    for generator in (generate_par_data, generate_oscillator_data):
        example = generator(n_samples=240, seed=3)
        assert len(example.clean) == len(example.contaminated) == len(example.labels)
        assert example.cycle_length >= 2
