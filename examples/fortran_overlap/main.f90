! gtoint from Fortran 2003 through the C ABI (iso_c_binding): water / def2-SVP, traces of S and T.
!
! NOT COMPILED HERE: no Fortran compiler was available when this file was written. It follows the
! declarations of include/gtoint/gtoint.h; treat it as a template and report problems.
!
! Layout reminder: gtoint matrices are ROW-MAJOR. A Fortran array S(n,n) filled by gtoint_overlap holds
! S(j,i) = S_ij (the transpose); for symmetric matrices (overlap, kinetic, Coulomb metrics) this is
! the same matrix. For a tensor T[i][j][k] declare T(nk,nj,ni) (reversed extents) and read T(k,j,i).
!
! Build (gfortran, gtoint built static with the same C++ runtime available at link time; adapt the
! libraries to your installation - the CMake package gtoint exports the exact set in
! gtoint::gtoint INTERFACE_LINK_LIBRARIES):
!   gfortran main.f90 -L<prefix>/lib -lgtoint <openmp runtime> <mkl libs> -lstdc++ -o fortran_overlap
module gtoint_c
  use iso_c_binding
  implicit none
  integer(c_int), parameter :: GTOINT_NORM_UNIT = 0
  interface
    function gtoint_basis_from_gaussian94(out, path, natom, z, xyz, spherical, normalization) &
        bind(c, name='gtoint_basis_from_gaussian94') result(rc)
      import :: c_ptr, c_char, c_int, c_int64_t, c_double
      type(c_ptr), intent(out) :: out
      character(kind=c_char), intent(in) :: path(*)        ! NUL-terminated
      integer(c_int64_t), value :: natom
      integer(c_int), intent(in) :: z(*)
      real(c_double), intent(in) :: xyz(*)                 ! xyz(3,natom) column-major = [atom][xyz] row-major, bohr
      integer(c_int), value :: spherical, normalization
      integer(c_int) :: rc
    end function
    function gtoint_basis_nbf(basis, nbf) bind(c, name='gtoint_basis_nbf') result(rc)
      import :: c_ptr, c_int, c_int64_t
      type(c_ptr), value :: basis
      integer(c_int64_t), intent(out) :: nbf
      integer(c_int) :: rc
    end function
    ! opts is a gtoint_exec_options*; pass c_null_ptr for the defaults
    function gtoint_overlap(basis, out, nout, opts) bind(c, name='gtoint_overlap') result(rc)
      import :: c_ptr, c_int, c_int64_t, c_double
      type(c_ptr), value :: basis
      real(c_double), intent(out) :: out(*)
      integer(c_int64_t), value :: nout
      type(c_ptr), value :: opts
      integer(c_int) :: rc
    end function
    function gtoint_kinetic(basis, out, nout, opts) bind(c, name='gtoint_kinetic') result(rc)
      import :: c_ptr, c_int, c_int64_t, c_double
      type(c_ptr), value :: basis
      real(c_double), intent(out) :: out(*)
      integer(c_int64_t), value :: nout
      type(c_ptr), value :: opts
      integer(c_int) :: rc
    end function
    function gtoint_basis_destroy(basis) bind(c, name='gtoint_basis_destroy') result(rc)
      import :: c_ptr, c_int
      type(c_ptr), value :: basis
      integer(c_int) :: rc
    end function
    function gtoint_last_error() bind(c, name='gtoint_last_error') result(msg)
      import :: c_ptr
      type(c_ptr) :: msg
    end function
  end interface
end module gtoint_c

program fortran_overlap
  use iso_c_binding
  use gtoint_c
  implicit none
  real(c_double), parameter :: ang2bohr = 1.8897261246257702_c_double
  integer(c_int) :: z(3)
  real(c_double) :: xyz(3, 3)
  type(c_ptr) :: basis
  integer(c_int64_t) :: nbf
  real(c_double), allocatable :: s(:, :), t(:, :)
  real(c_double) :: trs, trt
  integer :: i, rc
  character(len=256) :: path

  z = [8, 1, 1]
  xyz(:, 1) = [0.0_c_double, 0.0_c_double, 0.1173_c_double * ang2bohr]
  xyz(:, 2) = [0.0_c_double, 0.7572_c_double * ang2bohr, -0.4692_c_double * ang2bohr]
  xyz(:, 3) = [0.0_c_double, -0.7572_c_double * ang2bohr, -0.4692_c_double * ang2bohr]
  path = 'data/basis/def2-svp.gbs'
  if (command_argument_count() > 0) call get_command_argument(1, path)

  rc = gtoint_basis_from_gaussian94(basis, trim(path)//c_null_char, 3_c_int64_t, z, xyz, 1_c_int, GTOINT_NORM_UNIT)
  if (rc /= 0) call fail('basis')
  rc = gtoint_basis_nbf(basis, nbf)
  if (rc /= 0) call fail('nbf')
  allocate (s(nbf, nbf), t(nbf, nbf))
  rc = gtoint_overlap(basis, s, nbf * nbf, c_null_ptr)
  if (rc /= 0) call fail('overlap')
  rc = gtoint_kinetic(basis, t, nbf * nbf, c_null_ptr)
  if (rc /= 0) call fail('kinetic')
  trs = 0.0_c_double
  trt = 0.0_c_double
  do i = 1, int(nbf)
    trs = trs + s(i, i)
    trt = trt + t(i, i)
  end do
  print '(a,i0)', 'nbf = ', nbf
  print '(a,f16.10)', 'trace(S) = ', trs
  print '(a,f16.10)', 'trace(T) = ', trt
  rc = gtoint_basis_destroy(basis)

contains

  subroutine fail(what)
    character(len=*), intent(in) :: what
    character(kind=c_char), pointer :: msg(:)
    integer :: k
    ! gtoint_last_error() returns a NUL-terminated C string: print it character by character
    call c_f_pointer(gtoint_last_error(), msg, [512])
    write (*, '(a,a,a)', advance='no') 'gtoint error in ', what, ': '
    do k = 1, 512
      if (msg(k) == c_null_char) exit
      write (*, '(a)', advance='no') msg(k)
    end do
    write (*, *)
    stop 1
  end subroutine fail

end program fortran_overlap
