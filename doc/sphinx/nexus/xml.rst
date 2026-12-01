=============
XML functions
=============

.. automodule:: pninexus.nexus
   :noindex:

.. currentmodule:: pninexus.nexus

The :py:mod:`pninexus.nexus` package creates NeXus structures from XML, see
:ref:`nexus-xml`.

.. autofunction:: create_from_string(parent, xml)

   creates objects below `parent` from an XML string

.. autofunction:: create_from_file(parent, path)

   creates objects below `parent` from an XML file

.. autofunction:: create_from_string_with_report

.. autofunction:: create_from_file_with_report

.. py:class:: Dialect

   XML dialect, requires libpninexus >= 3.7.0

   .. py:attribute:: PNINEXUS

      the default objects of libpninexus

   .. py:attribute:: NEXDATAS

      the objects of the NeXus Data Writer

.. autoclass:: SkippedObject

.. py:data:: XML_REPORT

   :py:const:`True` if :py:func:`create_from_string_with_report`,
   :py:func:`create_from_file_with_report` and :py:class:`Dialect` are
   available, i.e. python-pninexus is built with libpninexus >= 3.7.0
