! ==============================================================================
! Standalone offline GMAO perturbation replay driver (Step 1 - Part D3).
!
! Description:
!     Links directly against the unmodified NASA LISF 7.5 GMAO perturbation
!     routines (LIS_ran2_gasdev, nr_jacobi, landpert_module, random_fields,
!     landpert_routines) WITHOUT LIS. Replays exact hourly forcing (N_pert=2,
!     lognormal multiplicative, std=[0.30, 0.50], tcorr=86400s, ccorr=-0.8,
!     dtstep=900s) and 3-hourly state (N_pert=4, additive, std=[0.004,0,0,0],
!     tcorr=43200s, dtstep=900s) perturbation sequences on 35 selected cells
!     (each using its exact 1x1 or 1x2 generate_white_field stencil).
!     Writes end-of-month (rseed, ntrmdt) for bit-for-bit DAPERT validation
!     and full time series of generated perturbations per member.
! Author: M. El Aabaribaoune (@um6p)
! Created: 2026-12-19    Last modified: 2026-12-19
! ==============================================================================
program replay_gmao_driver
  use LIS_ran2_gasdev,  only : NRANDSEED
  use landpert_module,  only : pert_param_type, allocate_pert_param
  use landpert_routines, only : get_pert, get_sqrt_corr_matrix
  implicit none

  character(len=512) :: in_file, out_file
  integer :: n_cells, n_ens, n_pert, n_steps, ptype_int
  real :: dtstep, tcorr, std_max, dx, dy
  integer :: ic, j, k, m, istep, ny_s, target_j, ierr
  real, allocatable :: std_vec(:), ccorr_in(:,:), ccorr_sqrt(:,:)
  integer, allocatable :: ny_stencil(:), target_pos(:)
  integer, allocatable :: rseed_s(:,:,:,:)
  real, allocatable :: ntrmdt_s(:,:,:,:), pert_s(:,:,:,:), std_grid(:,:,:)
  real, allocatable :: pert_out(:,:,:,:)
  real, allocatable :: final_ntrmdt(:,:,:)
  integer, allocatable :: final_rseed(:,:,:)
  type(pert_param_type), dimension(:), pointer :: pert_param

  if (command_argument_count() /= 2) then
     write(*,*) 'Usage: replay_gmao_driver <input_bin> <output_bin>'
     stop 1
  end if
  call get_command_argument(1, in_file)
  call get_command_argument(2, out_file)

  open(unit=10, file=trim(in_file), form='unformatted', access='stream', status='old', iostat=ierr)
  if (ierr /= 0) stop 'Failed to open input binary'

  read(10) n_cells, n_ens, n_pert, n_steps, ptype_int
  read(10) dtstep, tcorr, std_max, dx, dy

  allocate(std_vec(n_pert), ccorr_in(n_pert, n_pert), ccorr_sqrt(n_pert, n_pert))
  read(10) std_vec
  read(10) ccorr_in

  allocate(ny_stencil(n_cells), target_pos(n_cells))
  read(10) ny_stencil
  read(10) target_pos

  ! Compute square-root of cross-correlation matrix exactly as in assemble_pert_param_local
  if (n_pert > 1) then
     call get_sqrt_corr_matrix(n_pert, ccorr_in, ccorr_sqrt)
  else
     ccorr_sqrt(1,1) = 1.0
  end if

  allocate(pert_out(n_pert, n_ens, n_steps, n_cells))
  allocate(final_ntrmdt(n_pert, n_ens, n_cells))
  allocate(final_rseed(NRANDSEED, n_ens, n_cells))

  do ic = 1, n_cells
     ny_s = ny_stencil(ic)
     target_j = target_pos(ic)

     allocate(rseed_s(NRANDSEED, 1, ny_s, n_ens))
     allocate(ntrmdt_s(n_pert, 1, ny_s, n_ens))
     allocate(pert_s(n_pert, 1, ny_s, n_ens))
     allocate(std_grid(n_pert, 1, ny_s))

     read(10) ntrmdt_s
     read(10) rseed_s

     nullify(pert_param)
     call allocate_pert_param(n_pert, 1, ny_s, pert_param)
     do m = 1, n_pert
        pert_param(m)%typ = ptype_int
        pert_param(m)%std_normal_max = std_max
        pert_param(m)%zeromean = .true.
        pert_param(m)%tcorr = tcorr
        pert_param(m)%xcorr = 0.0
        pert_param(m)%ycorr = 0.0
        pert_param(m)%mean(:,:) = 0.0
        pert_param(m)%std(:,:) = std_vec(m)
        std_grid(m,:,:) = std_vec(m)
        do k = 1, n_pert
           pert_param(m)%ccorr(k,:,:) = ccorr_sqrt(m, k)
        end do
     end do

     do istep = 1, n_steps
        call get_pert( &
             n_pert, n_ens, 1, ny_s, &
             1, ny_s, &
             dx, dy, dtstep, &
             std_grid, &
             pert_param, &
             rseed_s, &
             ntrmdt_s, &
             pert_s )
        do m = 1, n_ens
           do k = 1, n_pert
              pert_out(k, m, istep, ic) = pert_s(k, 1, target_j, m)
           end do
        end do
     end do

     do m = 1, n_ens
        do k = 1, n_pert
           final_ntrmdt(k, m, ic) = ntrmdt_s(k, 1, target_j, m)
        end do
        do j = 1, NRANDSEED
           final_rseed(j, m, ic) = rseed_s(j, 1, target_j, m)
        end do
     end do

     do m = 1, n_pert
        deallocate(pert_param(m)%mean, pert_param(m)%std, pert_param(m)%ccorr)
     end do
     deallocate(pert_param)
     deallocate(rseed_s, ntrmdt_s, pert_s, std_grid)
  end do

  close(10)

  open(unit=20, file=trim(out_file), form='unformatted', access='stream', status='replace', iostat=ierr)
  if (ierr /= 0) stop 'Failed to open output binary'
  write(20) final_ntrmdt
  write(20) final_rseed
  write(20) pert_out
  close(20)

  deallocate(std_vec, ccorr_in, ccorr_sqrt, ny_stencil, target_pos)
  deallocate(pert_out, final_ntrmdt, final_rseed)
end program replay_gmao_driver
