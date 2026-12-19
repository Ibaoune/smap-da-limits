! ==============================================================================
! Minimal stub modules allowing standalone compilation of unmodified NASA LISF
! GMAO perturbation routines (landpert_routines.F90, random_fields.F90,
! nr_jacobi.F90, landpert_module.F90, LIS_ran2_gasdev.F90) WITHOUT LIS or ESMF.
!
! Author: M. El Aabaribaoune (@um6p)
! Created: 2026-12-19
! ==============================================================================

module nr_fft
  implicit none
contains
  subroutine fourn(ndim_data, data, nn, ndim, isign)
    integer, intent(in) :: ndim_data, ndim, isign
    integer, intent(in) :: nn(ndim)
    real, intent(inout) :: data(ndim_data)
    stop 'nr_fft::fourn should never be called when xcorr=ycorr=0'
  end subroutine fourn
end module nr_fft

module ESMF
  implicit none
  type :: ESMF_State
     integer :: dummy = 0
  end type ESMF_State
  type :: ESMF_Field
     integer :: dummy = 0
  end type ESMF_Field

  interface ESMF_StateGet
     module procedure esmf_state_get_count
     module procedure esmf_state_get_names
     module procedure esmf_state_get_field
  end interface ESMF_StateGet

  interface ESMF_AttributeGet
     module procedure esmf_attr_get_int
     module procedure esmf_attr_get_real
     module procedure esmf_attr_get_real1d
  end interface ESMF_AttributeGet
contains
  subroutine esmf_state_get_count(st, itemCount, rc)
    type(ESMF_State), intent(in) :: st
    integer, intent(out) :: itemCount
    integer, intent(out), optional :: rc
    itemCount = 0
    if (present(rc)) rc = 0
  end subroutine
  subroutine esmf_state_get_names(st, itemNameList, rc)
    type(ESMF_State), intent(in) :: st
    character(len=*), intent(out) :: itemNameList(:)
    integer, intent(out), optional :: rc
    itemNameList = ''
    if (present(rc)) rc = 0
  end subroutine
  subroutine esmf_state_get_field(st, name, field, rc)
    type(ESMF_State), intent(in) :: st
    character(len=*), intent(in) :: name
    type(ESMF_Field), intent(out) :: field
    integer, intent(out), optional :: rc
    field%dummy = 0
    if (present(rc)) rc = 0
  end subroutine
  subroutine esmf_attr_get_int(field, name, val, rc)
    type(ESMF_Field), intent(in) :: field
    character(len=*), intent(in) :: name
    integer, intent(out) :: val
    integer, intent(out), optional :: rc
    val = 0
    if (present(rc)) rc = 0
  end subroutine
  subroutine esmf_attr_get_real(field, name, val, rc)
    type(ESMF_Field), intent(in) :: field
    character(len=*), intent(in) :: name
    real, intent(out) :: val
    integer, intent(out), optional :: rc
    val = 0.0
    if (present(rc)) rc = 0
  end subroutine
  subroutine esmf_attr_get_real1d(field, name, val, rc)
    type(ESMF_Field), intent(in) :: field
    character(len=*), intent(in) :: name
    real, intent(out) :: val(:)
    integer, intent(out), optional :: rc
    val = 0.0
    if (present(rc)) rc = 0
  end subroutine
end module ESMF

module LIS_logMod
  implicit none
  integer :: LIS_logunit = 6
contains
  subroutine LIS_verify(rc, msg)
    integer, intent(in) :: rc
    character(len=*), intent(in), optional :: msg
    if (rc /= 0) stop 'LIS_verify failed'
  end subroutine LIS_verify
  subroutine LIS_endrun()
    stop 'LIS_endrun called'
  end subroutine LIS_endrun
end module LIS_logMod

module LIS_coreMod
  implicit none
  logical :: LIS_masterproc = .true.
  type :: lis_rc_type
     integer :: ngrid(1) = 1
     integer :: lnc(1) = 1
     integer :: lnr(1) = 1
     integer :: gnc(1) = 1
     integer :: gnr(1) = 1
     integer :: plevel = 0
     integer :: obs_ngrid(1) = 1
     integer :: obs_lnc(1) = 1
     integer :: obs_lnr(1) = 1
     integer :: obs_gnc(1) = 1
     integer :: obs_gnr(1) = 1
  end type lis_rc_type
  type :: lis_dom_type
     integer, allocatable :: gindex(:,:)
  end type lis_dom_type
  type(lis_rc_type) :: LIS_rc
  type(lis_dom_type) :: LIS_domain(1)
end module LIS_coreMod

module LIS_historyMod
  implicit none
contains
  subroutine LIS_gather_1dgrid_to_2dgrid(n, gvar, lvar)
    integer, intent(in) :: n
    real, intent(out) :: gvar(:,:)
    real, intent(in) :: lvar(:)
    gvar = 0.0
  end subroutine
  subroutine LIS_gather_1dgrid_to_2dgrid_obs(n, k, gvar, lvar)
    integer, intent(in) :: n, k
    real, intent(out) :: gvar(:,:)
    real, intent(in) :: lvar(:)
    gvar = 0.0
  end subroutine
end module LIS_historyMod

module LIS_DAobservationsMod
  use LIS_coreMod, only : lis_dom_type
  implicit none
  type(lis_dom_type) :: LIS_obs_domain(1,1)
end module LIS_DAobservationsMod
